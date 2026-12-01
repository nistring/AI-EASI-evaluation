#!/usr/bin/env python
"""Whole-body adaptation of the two-stage baseline's stage-1 lesion segmenter (same data mix as the proposed whole-body model).

    CUDA_VISIBLE_DEVICES=0 python baselines/two_stage_wb_seg_train.py --seed 0

Starts from the ROI-trained DeepLabV3-ResNet50 runs/baselines/two_stage/seg/seed<S>/last.pt (final epoch, as the proposed whole-body
model starts from the ROI final-epoch checkpoint; weights only, fresh AdamW) and fine-tunes it on the SAME data mix as
the proposed whole-body model (configs/wb_hpunet.yaml, main.AtopyDataModule):
  ROI       loader roi_train with wholebody=True (roi_train_transforms; SNUH train split, random_state 42), 6 images per
            micro-batch, target = union of the 2 rater masks (stage-1 convention of baselines/two_stage.py);
  non-AD    loader wb_train ('20 Int. NL photos, 10 random crops each, all-zero target), 3 photos per micro-batch;
  WB lesion SNUBH-adult whole photos of the 9 TRAIN patient groups (configs/splits/20_ext_whole_train.txt, 146 photos;
            holdout/test patients never seen), 10 random crops each with the lesion_area mask (inside the
            skin mask) as target, 3 photos per micro-batch -- loader.WholeBodyLesionTrainDataset's cropping/augmentation
            code (subclassed below to return the binary mask only; grades are not used by stage 1).
  => per micro-batch 6 ROI images + 60 WB crops; accumulate 4 (effective [24 ROI, 24 WB photos]), epoch = one pass over
     the ROI loader (247 micro-batches; the WB loaders cycle = Lightning CombinedLoader "max_size_cycle").
  1:1 mix as for the HPU-Net, which sees each ROI image 10x (2 masks x 5 grades), i.e. 60 ROI samples + 60 WB crops per
  micro-batch. Stage 1 has one (union) mask per ROI image, so each ROI image gets loss weight --roi-weight 10 in the
  BCE mean and in the batch soft Dice (exactly equivalent to repeating it 10x in the loss; BatchNorm statistics use the
  66 distinct images).
Optimisation (as configs/wb_hpunet.yaml): AdamW lr 1e-5 (weight decay 0.01 = the two-stage default), linear warmup over 124 optimizer
steps from 0.01 x lr, then gamma 0.98 per epoch (per-step LambdaLR, identical to main.LitModel.configure_optimizers),
100 epochs (the corrected HPU-Net WB fine-tune uses 30: its val loss is flat after ~20 epochs, while this segmenter's tune loss
keeps falling to epochs 45-90; the longer budget favours the baseline), bf16 autocast, grad-norm clip 0.5, non-finite-gradient steps skipped (train.skip_nonfinite_grad).
Colour: default = the original two-stage preprocessing (no colour constancy, full ColorJitter). --color-fix = the revised
pipeline of the proposed model (Shades-of-Gray colour constancy, brightness/contrast jitter), init from the colour-fixed ROI
segmenter. Resume restores model/optimizer/scheduler/epoch, not the RNG / DataLoader states (a resumed run is not bitwise
identical to an uninterrupted one).
Loss = BCE + soft Dice (smooth 1), as baselines/two_stage.py stage 1.
Validation per epoch (selection only; the reporting rule is the final epoch = last.pt): ROI tune split (union mask,
roi_test_transforms) + non-AD val crops, same weighted loss; also ROI Dice@0.5 and the non-AD false-positive fraction.

Outputs: <out>/seed<S>/{last.pt, best.pt, resume.pt, log.csv, args.json}; checkpoints are {"model", "epoch",
"tune_loss", "args"} as in baselines/two_stage.py (two_stage.load_state works). Re-running resumes from resume.pt.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import baselines.two_stage as TS  # noqa: E402  (read-only import; chdirs to the repo root)
from loader import WholeBodyLesionTrainDataset, get_dataset, read_split  # noqa: E402  (read-only import)
from transforms import wholebody_lesion_train_transforms, with_color_jitter  # noqa: E402


class LesionMaskDataset(WholeBodyLesionTrainDataset):
    """SNUBH WB lesion source with a binary lesion target: WholeBodyLesionTrainDataset's loading, skin masking, bbox
    crop and paired augmentation, with a constant 'grade' of 1 inside the lesion_area mask (1 channel)."""

    def __init__(self, root, idx, transforms, color_constancy=None):
        Dataset.__init__(self)
        self.root, self.transforms, self.color_constancy = root, transforms, color_constancy
        self.source, self.teacher_dir, self.teacher_rule, self.lesion_threshold = "masks_rater3", None, None, 2
        self.idx = list(idx)
        self.grades = {x: np.ones(1, np.uint8) for x in self.idx}  # -> seg = lesion mask (1 x H x W)


def atomic_save(obj, path):
    """torch.save to a temp file, then os.replace: a stop during the save cannot leave a corrupt checkpoint."""
    tmp = Path(f"{path}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def weighted_seg_loss(logits, target, weight, smooth=1.0):
    """BCE + batch soft Dice with per-image weights (= repeating image i weight_i times). logits B1HW, target BHW."""
    logits = logits.float().squeeze(1)
    w = weight.view(-1, 1, 1)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum() / (w.sum() * target[0].numel())
    prob = torch.sigmoid(logits)
    inter = (w * prob * target).sum()
    dice = 1.0 - (2.0 * inter + smooth) / ((w * prob).sum() + (w * target).sum() + smooth)
    return bce + dice


def cycle(loader):
    while True:
        for b in loader:
            yield b


def make_batch(roi, nonad, les, roi_weight, device):
    img = torch.cat([roi["img"], nonad["img"].flatten(0, 1), les["img"].flatten(0, 1)]).to(device, non_blocking=True)
    t_roi = roi["seg"].any(1).float()  # B H W (union of the 2 rater masks)
    t_nonad = torch.zeros((nonad["img"].shape[0] * nonad["img"].shape[1],) + t_roi.shape[1:])
    t_les = (les["seg"].flatten(0, 1)[:, 0] > 0).float()
    target = torch.cat([t_roi, t_nonad, t_les]).to(device, non_blocking=True)
    w = torch.cat([torch.full((len(t_roi),), float(roi_weight)), torch.ones(len(t_nonad) + len(t_les))]).to(device)
    return img, target, w, len(t_roi), len(t_nonad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init", default=None, help="default: runs/baselines/two_stage/seg/seed<S>/last.pt")
    ap.add_argument("--out", default="runs/baselines/two_stage_wb/seg_wb")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, nargs=2, default=[6, 6], help="per micro-batch [ROI images, WB photos]")
    ap.add_argument("--wb-lesion-fraction", type=float, default=0.5)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--roi-weight", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--warmup-steps", type=int, default=124)
    ap.add_argument("--warmup-start-factor", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lesion-num-workers", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--color-fix", action="store_true",
                    help="revised colour pipeline (Shades-of-Gray constancy, brightness/contrast jitter only), as the proposed model; "
                         "defaults: --init runs/baselines/two_stage_color/seg/seed<S>/last.pt, "
                         "--out runs/baselines/two_stage_color_wb/seg_wb")
    ap.add_argument("--max-train-batches", type=int, default=None, help="smoke tests only")
    ap.add_argument("--max-val-batches", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    root_ts = "runs/baselines/two_stage_color" if args.color_fix else "runs/baselines/two_stage"
    if args.init is None:
        args.init = f"{root_ts}/seg/seed{args.seed}/last.pt"
    if args.color_fix and args.out == "runs/baselines/two_stage_wb/seg_wb":
        args.out = "runs/baselines/two_stage_color_wb/seg_wb"
    jit, cc = ("brightness_contrast", "shades_of_gray") if args.color_fix else ("default", None)
    out = Path(args.out) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    TS.seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    # data (same sources / splits / transforms as the proposed whole-body model, minus colour constancy; see docstring)
    roi_train, roi_val = get_dataset("roi_train", wholebody=True, color_jitter=jit, color_constancy=cc)
    wb_train, wb_val = get_dataset("wb_train", color_jitter=jit, color_constancy=cc)
    root = "data/'20 Ext. (SNUBH-adult)"
    les_train = LesionMaskDataset(root, sorted(read_split("20_ext_whole", "train")),
                                  with_color_jitter(wholebody_lesion_train_transforms, jit), color_constancy=cc)
    n_les = int(round(args.batch_size[1] * args.wb_lesion_fraction))
    n_nonad = args.batch_size[1] - n_les
    assert 0 < n_les < args.batch_size[1]
    g = torch.Generator()
    g.manual_seed(args.seed)

    def dl(ds, bs, nw, shuffle):
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=nw, pin_memory=device.type == "cuda",
                          worker_init_fn=TS.worker_init_fn, generator=g if shuffle else None, drop_last=False,
                          persistent_workers=nw > 0)

    dl_roi = dl(roi_train, args.batch_size[0], args.num_workers, True)
    it_nonad = cycle(dl(wb_train, n_nonad, args.num_workers, True))
    it_les = cycle(dl(les_train, n_les, args.lesion_num_workers, True))
    dl_roi_val = dl(roi_val, args.batch_size[0], args.num_workers, False)
    dl_nonad_val = dl(wb_val, n_nonad, args.num_workers, False)
    n_train = len(dl_roi) if args.max_train_batches is None else min(len(dl_roi), args.max_train_batches)
    steps_per_epoch = math.ceil(n_train / args.accumulate)
    print(f"[seg_wb] ROI {len(roi_train)}/{len(roi_val)}  non-AD {len(wb_train)}/{len(wb_val)}  WB lesion {len(les_train)} "
          f"| micro-batch ROI {args.batch_size[0]} + non-AD {n_nonad}x10 + lesion {n_les}x10, accumulate "
          f"{args.accumulate}, {n_train} micro-batches = {steps_per_epoch} steps / epoch -> {out}", flush=True)

    model = TS.SegNet(pretrained=False).to(device)
    TS.load_state(model, args.init)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_factor(step):  # = main.LitModel.configure_optimizers with warmup
        warm = args.warmup_start_factor + (1.0 - args.warmup_start_factor) * min(1.0, step / args.warmup_steps)
        return warm * args.gamma ** (step // steps_per_epoch)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_factor)
    start_epoch, best, n_skipped, best_epoch = 0, float("inf"), 0, -1
    log_path = out / "log.csv"
    if (out / "resume.pt").is_file():
        st = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_epoch, best, n_skipped, best_epoch = st["epoch"] + 1, st["best"], st["n_skipped"], st.get("best_epoch", -1)
        print(f"[seg_wb] resumed after epoch {st['epoch']}", flush=True)
    else:
        with open(out / "args.json", "w") as f:
            json.dump(vars(args), f, indent=2)
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "tune_loss", "roi_dice", "nonad_fpf", "skipped_steps",
                                    "best_epoch", "epoch_sec"])
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else dict(device_type="cpu", enabled=False)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        model.train()
        opt.zero_grad(set_to_none=True)
        tot, cnt = 0.0, 0
        for i, roi in enumerate(dl_roi):
            if i >= n_train:
                break
            img, target, w, _, _ = make_batch(roi, next(it_nonad), next(it_les), args.roi_weight, device)
            with torch.autocast(**amp):
                logits = model(img)
            loss = weighted_seg_loss(logits, target, w)
            (loss / args.accumulate).backward()
            if (i + 1) % args.accumulate == 0 or i + 1 == n_train:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not all(bool(torch.isfinite(gr).all()) for gr in grads):
                    n_skipped += 1
                    print(f"WARNING: non-finite gradient at epoch {epoch} micro-batch {i}; step skipped", flush=True)
                    opt.zero_grad(set_to_none=True)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                sched.step()  # per optimizer step (a skipped step still advances the schedule, as Lightning)
            tot += loss.item()
            cnt += 1
        train_loss = tot / max(cnt, 1)

        model.eval()
        vtot, vcnt, d_num, d_den, fp, fpn = 0.0, 0, 0.0, 0.0, 0.0, 0.0
        it_nv = cycle(dl_nonad_val)
        with torch.no_grad():
            for i, roi in enumerate(dl_roi_val):
                if args.max_val_batches is not None and i >= args.max_val_batches:
                    break
                nonad = next(it_nv)
                img = torch.cat([roi["img"], nonad["img"].flatten(0, 1)]).to(device)
                t_roi = roi["seg"].any(1).float()
                target = torch.cat([t_roi, torch.zeros((img.shape[0] - len(t_roi),) + t_roi.shape[1:])]).to(device)
                w = torch.cat([torch.full((len(t_roi),), args.roi_weight), torch.ones(img.shape[0] - len(t_roi))]).to(device)
                with torch.autocast(**amp):
                    logits = model(img)
                vtot += weighted_seg_loss(logits, target, w).item()
                vcnt += 1
                pred = torch.sigmoid(logits.float().squeeze(1)) > 0.5
                pr, tr = pred[: len(t_roi)].float(), target[: len(t_roi)]
                d_num += 2 * (pr * tr).sum().item()
                d_den += (pr.sum() + tr.sum()).item()
                # body pixels: the zero-padded/masked background is (0 - mean) / std after loader normalisation
                bg = (-torch.tensor(TS.DS_MEAN) / torch.tensor(TS.DS_STD)).view(1, 3, 1, 1)
                body = ((nonad["img"].flatten(0, 1) - bg).abs().sum(1) > 1e-3).to(device)
                fp += (pred[len(t_roi):] & body).sum().item()
                fpn += body.sum().item()
        tune_loss = vtot / max(vcnt, 1)
        ckpt = {"model": model.state_dict(), "epoch": epoch, "tune_loss": tune_loss, "args": vars(args)}
        if tune_loss < best:
            best, best_epoch = tune_loss, epoch
            atomic_save(ckpt, out / "best.pt")
        atomic_save(ckpt, out / "last.pt")
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "best": best, "best_epoch": best_epoch, "n_skipped": n_skipped}, out / "resume.pt")
        dt = time.time() - t0
        roi_dice, fpf = d_num / max(d_den, 1e-8), fp / max(fpn, 1)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{lr:.6g}", f"{train_loss:.5f}", f"{tune_loss:.5f}", f"{roi_dice:.4f}",
                                    f"{fpf:.4f}", n_skipped, best_epoch, f"{dt:.1f}"])
        mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        print(f"epoch {epoch:3d} lr {lr:.2e} train {train_loss:.4f} tune {tune_loss:.4f} roi_dice {roi_dice:.4f} "
              f"nonAD_FPF {fpf:.4f} skipped {n_skipped} ({dt:.0f}s, peak {mem:.1f} GiB)", flush=True)
    (out / "DONE").write_text(f"{args.epochs} epochs\n")


if __name__ == "__main__":
    main()
