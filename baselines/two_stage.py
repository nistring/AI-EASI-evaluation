"""Literature-style two-stage EASI baseline ("segment, then classify").

Stage 1: binary lesion segmentation (torchvision DeepLabV3, ImageNet ResNet-50
backbone) trained on the consensus (union) of the 2 rater masks with BCE + Dice.
Stage 2: image-level classifier, 4 signs x 4 grades (ResNet-50 or ViT-S/16),
trained with CE on the per-sign median of the 5 raters ("hard") or with
soft-label CE on the per-sign empirical rater distribution ("soft").

EASI_sign = area2score(stage-1 lesion fraction) x severity_sign. The evaluation
writes results.pkl in exactly the layout of main.py's test_step/on_test_end, so
stat/analyze.py-style code runs unchanged.

Usage (from anywhere; the script chdirs to the repo root because the dataset
paths in loader.py are relative):

    CUDA_VISIBLE_DEVICES=0 python baselines/two_stage.py --stage seg --seed 0
    CUDA_VISIBLE_DEVICES=0 python baselines/two_stage.py --stage cls --backbone resnet50 --labels hard --seed 0
    CUDA_VISIBLE_DEVICES=0 python baselines/two_stage.py --stage eval --backbone resnet50 --labels hard --seed 0

Pretraining ablation: add --no-pretrained to every stage (seg, cls, eval). Both stages are then trained from random
initialisation (DeepLabV3 weights_backbone=None; classifier weights=None / timm pretrained=False) and all outputs go to
separate directories (<out>/seg_scratch/, <out>/<backbone>_<labels>_scratch/), so pretrained results are never
overwritten. Everything else (input re-normalisation, losses, schedule) is unchanged.

See baselines/README.md for details.
"""

import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)  # loader.py uses repo-relative data paths

from loader import get_dataset  # noqa: E402  (read-only import)
from utils import area2score, generalized_energy_distance  # noqa: E402  (read-only import)

SIGNS = ["Erythema", "Edema/Papulation", "Excoriation", "Lichenification"]
NUM_SIGNS = 4
NUM_GRADES = 4

# loader.norm_transforms normalises with these dataset statistics; pretrained
# backbones expect their own normalisation, so the models undo it first.
DS_MEAN = (0.7040, 0.5334, 0.4461)
DS_STD = (0.1202, 0.1145, 0.1158)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VIT_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class Renorm(nn.Module):
    """Map dataset-normalised input back to [0,1] and re-normalise for a pretrained backbone (fixed affine map)."""

    def __init__(self, mean, std):
        super().__init__()
        ds_mean = torch.tensor(DS_MEAN).view(1, 3, 1, 1)
        ds_std = torch.tensor(DS_STD).view(1, 3, 1, 1)
        mean = torch.tensor(mean).view(1, 3, 1, 1)
        std = torch.tensor(std).view(1, 3, 1, 1)
        # y = (x * ds_std + ds_mean - mean) / std = x * a + b
        self.register_buffer("a", ds_std / std)
        self.register_buffer("b", (ds_mean - mean) / std)

    def forward(self, x):
        return x * self.a + self.b


class SegNet(nn.Module):
    """Stage 1: DeepLabV3-ResNet50 (ImageNet backbone), 1 output channel (lesion logit)."""

    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet50_Weights
        from torchvision.models.segmentation import deeplabv3_resnet50

        self.renorm = Renorm(IMAGENET_MEAN, IMAGENET_STD)
        self.net = deeplabv3_resnet50(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None,
                                      num_classes=1)

    def forward(self, x):
        return self.net(self.renorm(x))["out"]  # B1HW logits at input resolution


class ClsNet(nn.Module):
    """Stage 2: image-level classifier with 4 sign heads x 4 grades (one linear layer, reshaped)."""

    def __init__(self, backbone, pretrained=True):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "resnet50":
            from torchvision.models import ResNet50_Weights, resnet50

            net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            net.fc = nn.Linear(net.fc.in_features, NUM_SIGNS * NUM_GRADES)
            self.renorm = Renorm(IMAGENET_MEAN, IMAGENET_STD)
        elif backbone == "vit_s16":
            import timm

            # img_size=256 keeps the paper's 256x256 input; timm resamples the 14x14 position embedding to 16x16.
            net = timm.create_model(VIT_NAME, pretrained=pretrained, num_classes=NUM_SIGNS * NUM_GRADES, img_size=256)
            cfg = timm.data.resolve_model_data_config(net)  # mean = std = (0.5, 0.5, 0.5) for augreg
            self.renorm = Renorm(cfg["mean"], cfg["std"])
        else:
            raise ValueError(backbone)
        self.net = net

    def forward(self, x):
        return self.net(self.renorm(x)).view(-1, NUM_SIGNS, NUM_GRADES)  # B x sign x grade logits


# ----------------------------------------------------------------------------
# Labels and losses
# ----------------------------------------------------------------------------
def consensus_mask(seg):
    """seg: B x 2 x H x W bool (2 raters) -> B x H x W float union mask."""
    return seg.any(1).float()


def seg_target(seg, target="union"):
    """Stage-1 training target: "union" of the 2 rater masks (default, original) or one rater's mask ("rater0" /
    "rater1"; revision: one segmenter per rater, combined sample-wise at evaluation by scripts_rev/two_stage_maps.py
    --seg-raters, so the prediction averages over both raters' outlines like the reference)."""
    if target == "union":
        return consensus_mask(seg)
    return seg[:, int(target[-1])].float()


def median_grade(grade):
    """grade: B x 5 x 4 (raters x signs) -> B x 4 per-sign median (exact integer for 5 raters)."""
    return grade.median(dim=1).values


def soft_grade(grade):
    """grade: B x 5 x 4 -> B x 4 x 4 per-sign empirical distribution over grades 0..3."""
    return F.one_hot(grade.long(), NUM_GRADES).float().mean(1)


def seg_loss(logits, target, smooth=1.0):
    """BCE + soft Dice (batch-level) on the consensus mask. logits B1HW, target BHW."""
    logits = logits.float().squeeze(1)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum()
    dice = 1.0 - (2.0 * inter + smooth) / (prob.sum() + target.sum() + smooth)
    return bce + dice


def cls_loss(logits, grade, labels):
    logits = logits.float()
    if labels == "hard":
        return F.cross_entropy(logits.reshape(-1, NUM_GRADES), median_grade(grade).reshape(-1))
    target = soft_grade(grade)
    return -(target * F.log_softmax(logits, -1)).sum(-1).mean()


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def _scratch(args):
    return "_scratch" if getattr(args, "no_pretrained", False) else ""


def run_dir(args):
    return Path(args.out) / f"{args.backbone}_{args.labels}{_scratch(args)}" / f"seed{args.seed}"


def _rater(args):
    t = getattr(args, "seg_target", "union")
    return "" if t == "union" else f"_r{t[-1]}"


def seg_dir(args, seed=None):
    return Path(args.out) / f"seg{_rater(args)}{_scratch(args)}" / f"seed{args.seed if seed is None else seed}"


def color_kwargs(args, train=False):
    """--color-fix: colour pipeline of the proposed model (configs/roi_hpunet.yaml): Shades-of-Gray colour
    constancy (p = 6) on every image, and brightness/contrast-only ColorJitter in training. Default: paper pipeline."""
    if not getattr(args, "color_fix", False):
        return {}
    kw = dict(color_constancy="shades_of_gray")
    if train:
        kw["color_jitter"] = "brightness_contrast"
    return kw


def subset(ds, n):
    return ds if n is None or n >= len(ds) else Subset(ds, list(range(n)))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


# ----------------------------------------------------------------------------
# Training (paper environment: micro-batch 16, accumulate 4, AdamW, StepLR 0.98/epoch, bf16, clip 0.5)
# ----------------------------------------------------------------------------
def train(args):
    device = torch.device("cuda")
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    if args.stage == "seg":
        out_dir = seg_dir(args)
        model = SegNet(pretrained=not args.no_pretrained)
    else:
        out_dir = run_dir(args) / "cls"
        model = ClsNet(args.backbone, pretrained=not args.no_pretrained)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), out_dir / "args.json")
    model = model.to(device)

    # same split (random_state=42) and augmentations as the paper; --color-fix: the revised HPU-Net colour pipeline
    train_ds, tune_ds = get_dataset("roi_train", **color_kwargs(args, train=True))
    print(f"[{args.stage}] train={len(train_ds)} tune={len(tune_ds)} -> {out_dir}", flush=True)

    g = torch.Generator()
    g.manual_seed(args.seed)
    common = dict(num_workers=args.num_workers, pin_memory=True, worker_init_fn=worker_init_fn,
                  persistent_workers=args.num_workers > 0)
    dl_train = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, **common)
    dl_tune = DataLoader(tune_ds, batch_size=args.batch_size, shuffle=False, **common)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=args.gamma)

    def compute(batch):
        img = batch["img"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img)
        if args.stage == "seg":
            target = seg_target(batch["seg"].to(device, non_blocking=True), args.seg_target)
            return seg_loss(out, target), out, target
        grade = batch["grade"].to(device, non_blocking=True)
        return cls_loss(out, grade, args.labels), out, grade

    log_path = out_dir / "log.csv"
    fields = ["epoch", "lr", "train_loss", "tune_loss", "tune_metric", "best_epoch", "epoch_sec"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    best, best_epoch, bad_epochs = float("inf"), -1, 0
    n_train = len(dl_train) if args.max_train_batches is None else min(len(dl_train), args.max_train_batches)
    for epoch in range(args.epochs):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        model.train()
        opt.zero_grad(set_to_none=True)
        tot, cnt = 0.0, 0
        for i, batch in enumerate(dl_train):
            if i >= n_train:
                break
            loss, _, _ = compute(batch)
            # Lightning semantics: loss / accumulate_grad_batches, step every k micro-batches and on the last batch.
            (loss / args.accumulate).backward()
            if (i + 1) % args.accumulate == 0 or i + 1 == n_train:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
            bs = batch["img"].shape[0]
            tot += loss.item() * bs
            cnt += bs
        sched.step()
        train_loss = tot / max(cnt, 1)

        # tuning loss (sample-weighted mean, like Lightning's on_epoch logging)
        model.eval()
        vtot, vcnt, m_num, m_den = 0.0, 0, 0.0, 0.0
        with torch.no_grad():
            for i, batch in enumerate(dl_tune):
                if args.max_val_batches is not None and i >= args.max_val_batches:
                    break
                loss, out, tgt = compute(batch)
                bs = batch["img"].shape[0]
                vtot += loss.item() * bs
                vcnt += bs
                if args.stage == "seg":  # Dice at 0.5 (global)
                    pred = (torch.sigmoid(out.float().squeeze(1)) > 0.5).float()
                    m_num += 2 * (pred * tgt).sum().item()
                    m_den += (pred.sum() + tgt.sum()).item()
                else:  # MAE of the argmax grade vs the rater mean, averaged over signs
                    pred = out.float().argmax(-1).float()
                    m_num += (pred - tgt.float().mean(1)).abs().mean(1).sum().item()
                    m_den += bs
        tune_loss = vtot / max(vcnt, 1)
        tune_metric = m_num / max(m_den, 1e-8)

        ckpt = {"model": model.state_dict(), "epoch": epoch, "tune_loss": tune_loss, "args": vars(args)}
        if tune_loss < best:
            best, best_epoch, bad_epochs = tune_loss, epoch, 0
            torch.save(ckpt, out_dir / "best.pt")
        else:
            bad_epochs += 1
        torch.save(ckpt, out_dir / "last.pt")
        dt = time.time() - t0
        row = [epoch, f"{lr:.6g}", f"{train_loss:.5f}", f"{tune_loss:.5f}", f"{tune_metric:.4f}", best_epoch, f"{dt:.1f}"]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        metric_name = "dice" if args.stage == "seg" else "grade_mae"
        print(f"epoch {epoch:3d} lr {lr:.2e} train {train_loss:.4f} tune {tune_loss:.4f} "
              f"{metric_name} {tune_metric:.4f} best@{best_epoch} ({dt:.1f}s, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)", flush=True)
        if args.patience > 0 and bad_epochs >= args.patience:
            print(f"early stop at epoch {epoch} (patience {args.patience})", flush=True)
            break
    save_json({"best_epoch": best_epoch, "best_tune_loss": best}, out_dir / "best.json")


# ----------------------------------------------------------------------------
# Evaluation -> results.pkl in main.py's layout
# ----------------------------------------------------------------------------
def load_state(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"loaded {path} (epoch {ckpt['epoch']}, tune_loss {ckpt['tune_loss']:.4f})", flush=True)
    return ckpt


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    seg_ckpt = Path(args.seg_ckpt) if args.seg_ckpt else seg_dir(args, args.seg_seed) / "best.pt"
    cls_ckpt = Path(args.cls_ckpt) if args.cls_ckpt else run_dir(args) / "cls" / "best.pt"

    seg_model = SegNet().to(device).eval()
    cls_model = ClsNet(args.backbone, pretrained=False).to(device).eval()
    load_state(seg_model, seg_ckpt)
    load_state(cls_model, cls_ckpt)
    T = args.mc_n

    for ds_name in args.test_datasets:
        ds = subset(get_dataset(ds_name, **color_kwargs(args)), args.max_test_images)
        dl = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
        # same fixed test seed as LitModel.on_test_start
        torch.manual_seed(0)
        np.random.seed(0)
        R = {k: [] for k in ["gt_area", "gt_severity", "gt_easi", "area", "severity", "easi", "ged"]}
        rows, file_names = [], []
        t0 = time.time()
        for batch in dl:
            img = batch["img"].to(device)
            seg = batch["seg"].to(device)  # BLHW bool (2 raters)
            gt_area = batch["area"]  # BL (area2score of each rater's mask fraction)
            if args.area_mode != "continuous":  # recompute GT area score with the same mapping as the prediction
                gt_area = torch.as_tensor(area2score(batch["seg"].float().mean((2, 3)).numpy(), args.area_mode)).float()
            grade = batch["grade"].to(device)  # BL'C (5 raters x 4 signs)
            B, _, H, W = seg.shape
            C = grade.shape[-1]

            # ground truth exactly as main.py test_step
            gt_easi = (gt_area[:, :, None, None] * grade.cpu()[:, None, :, :]).reshape(B, -1, C).numpy()  # BNC
            gt = (seg.reshape((B, -1, 1, 1, H, W)) * grade.reshape((B, 1, -1, C, 1, 1))).reshape((B, -1, C, H, W))

            with torch.autocast("cuda", dtype=torch.bfloat16):
                seg_logits = seg_model(img)
                cls_logits = cls_model(img)
            mask = torch.sigmoid(seg_logits.float()) > 0.5  # B1HW
            frac = mask.float().mean((1, 2, 3)).cpu().numpy()  # B
            area_score = np.asarray(area2score(frac.copy(), args.area_mode), dtype=np.float32)  # B
            probs = torch.softmax(cls_logits.float(), -1)  # B x sign x grade

            if args.labels == "hard":
                sev = probs.argmax(-1)[:, None, :].expand(B, T, C)  # T identical copies
            else:
                sev = torch.multinomial(probs.reshape(-1, NUM_GRADES), T, replacement=True)  # (B*C) x T
                sev = sev.reshape(B, C, T).permute(0, 2, 1).contiguous()  # B T C
            sev_np = sev.float().cpu().numpy()
            if args.zero_severity_without_lesion:
                sev_np = sev_np * (area_score > 0)[:, None, None]
            area = np.repeat(area_score[:, None], T, 1)  # B T
            easi = area[:, :, None] * sev_np  # B T C

            # per-pixel maps: each sample's severity painted uniformly onto the predicted lesion mask
            preds = mask[:, None].long() * sev.reshape(B, T, C, 1, 1).long()  # B T C H W
            if args.zero_severity_without_lesion:
                preds = preds * torch.from_numpy(area_score > 0).to(device).view(B, 1, 1, 1, 1).long()
            preds = preds.contiguous()
            ged = np.concatenate([generalized_energy_distance(gt[i:i + 1].contiguous(), preds[i:i + 1]) for i in range(B)])

            R["gt_area"].append(gt_area.numpy().astype(np.float32))
            R["gt_severity"].append(grade.cpu().numpy())
            R["gt_easi"].append(gt_easi.astype(np.float32))
            R["area"].append(area.astype(np.float32))
            R["severity"].append(np.nan_to_num(sev_np).astype(np.float32))
            R["easi"].append(easi.astype(np.float32))
            R["ged"].append(ged.astype(np.float32))
            file_names.extend(batch["file_name"])

            p = probs.cpu().numpy()
            for i in range(B):
                row = {"file_name": batch["file_name"][i], "pred_lesion_fraction": float(frac[i]),
                       "pred_area_score": float(area_score[i]),
                       "gt_lesion_fraction_union": float(seg[i].any(0).float().mean().item()),
                       "gt_area_score_mean": float(gt_area[i].mean())}
                for c, s in enumerate(SIGNS):
                    row[f"pred_sev_{s}"] = float(sev_np[i, :, c].mean())
                    row[f"pred_sev_sd_{s}"] = float(sev_np[i, :, c].std())
                    row[f"pred_expected_grade_{s}"] = float((p[i, c] * np.arange(NUM_GRADES)).sum())
                    row[f"gt_sev_mean_{s}"] = float(grade[i, :, c].float().mean().item())
                    row[f"pred_easi_{s}"] = float(easi[i, :, c].mean())
                    row[f"gt_easi_mean_{s}"] = float(gt_easi[i, :, c].mean())
                row["pred_easi_total_mean"] = float(easi[i].sum(-1).mean())
                row["pred_easi_total_sd"] = float(easi[i].sum(-1).std())
                row["gt_easi_total_mean"] = float(gt_easi[i].sum(-1).mean())
                row["gt_easi_total_sd"] = float(gt_easi[i].sum(-1).std())
                row["ged"] = float(ged[i])
                rows.append(row)

        res = {k: np.concatenate(v) for k, v in R.items()}
        out_dir = run_dir(args) / ("results" if args.area_mode == "continuous" else f"results_{args.area_mode}") / ds_name
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "results.pkl", "wb") as f:
            pickle.dump(res, f)
        pd.DataFrame(res["easi"].mean(1), columns=SIGNS, index=file_names).to_csv(out_dir / "easi.csv")
        pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)

        # quick summary (same definitions as stat/analyze.py)
        m = {
            "n": int(res["area"].shape[0]),
            "mae_area": float(np.abs(res["area"].mean(1) - res["gt_area"].mean(1)).mean()),
            "mae_easi": float(np.abs(res["easi"].sum(2).mean(1) - res["gt_easi"].sum(2).mean(1)).mean()),
            "mae_severity": {s: float(np.abs(res["severity"].mean(1)[:, c] - res["gt_severity"].mean(1)[:, c]).mean())
                             for c, s in enumerate(SIGNS)},
            "mae_easi_by_sign": {s: float(np.abs(res["easi"].mean(1)[:, c] - res["gt_easi"].mean(1)[:, c]).mean())
                                 for c, s in enumerate(SIGNS)},
            "mean_ged": float(res["ged"].mean()),
            "area_mode": args.area_mode, "seg_ckpt": str(seg_ckpt), "cls_ckpt": str(cls_ckpt), "mc_n": T,
            "eval_sec": round(time.time() - t0, 1),
        }
        save_json(m, out_dir / "metrics.json")
        print(f"[{ds_name}] " + " ".join(f"{k}={v.shape}" for k, v in res.items()), flush=True)
        print(f"[{ds_name}] {json.dumps(m)}", flush=True)


# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["seg", "cls", "eval"], required=True)
    p.add_argument("--backbone", choices=["resnet50", "vit_s16"], default="resnet50", help="stage-2 classifier (cls/eval)")
    p.add_argument("--labels", choices=["hard", "soft"], default="hard", help="median-label CE or soft-label CE (cls/eval)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/baselines/two_stage", help="output root (relative to the repo root)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="pretraining ablation: train both stages from random init (no ImageNet weights); outputs go to "
                        "<out>/seg_scratch/ and <out>/<backbone>_<labels>_scratch/. Pass it to seg, cls and eval.")
    p.add_argument("--seg-target", choices=["union", "rater0", "rater1"], default="union",
                   help="stage-1 target: union of the 2 rater masks (default) or one rater's mask (outputs <out>/seg_r0|seg_r1)")
    p.add_argument("--color-fix", action="store_true",
                   help="revised colour pipeline (Shades-of-Gray constancy; brightness/contrast jitter only). Use a separate "
                        "--out and pass it to seg, cls and eval.")
    # paper training environment
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16, help="per-GPU micro-batch (paper: 16)")
    p.add_argument("--accumulate", type=int, default=4, help="gradient accumulation (4 on 1 GPU -> effective 64)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW default, as in the paper")
    p.add_argument("--gamma", type=float, default=0.98, help="StepLR gamma per epoch")
    p.add_argument("--grad-clip", type=float, default=0.5)
    p.add_argument("--patience", type=int, default=0, help="early-stopping patience in epochs on the tuning loss (0 = off)")
    p.add_argument("--num-workers", type=int, default=12)
    # evaluation
    p.add_argument("--seg-ckpt", default=None, help="default: <out>/seg/seed<seg-seed>/best.pt")
    p.add_argument("--seg-seed", type=int, default=None, help="seed of the stage-1 model to pair with (default: --seed)")
    p.add_argument("--cls-ckpt", default=None, help="default: <out>/<backbone>_<labels>/seed<seed>/cls/best.pt")
    p.add_argument("--test-datasets", nargs="+", default=["19_int", "19_ext"])
    p.add_argument("--mc-n", type=int, default=32, help="T samples (paper: test.mc_n = 32)")
    p.add_argument("--area-mode", choices=["continuous", "discrete"], default="continuous",
                   help="area2score mapping for prediction and GT (paper: continuous; discrete = clinical bins)")
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--zero-severity-without-lesion", action="store_true",
                   help="set severity to 0 when the predicted area score is 0 (as utils.cal_EASI does); off by default")
    # smoke-test limits
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--max-test-images", type=int, default=None)
    args = p.parse_args()
    if args.seg_seed is None:
        args.seg_seed = args.seed
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.stage == "eval":
        evaluate(args)
    else:
        train(args)
