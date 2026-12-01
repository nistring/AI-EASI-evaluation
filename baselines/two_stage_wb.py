#!/usr/bin/env python
"""Two-stage baseline (baselines/two_stage.py) applied to WHOLE-BODY photos (two-stage vs HPU-Net on whole-body photos).

    python baselines/two_stage_wb.py --seg roi --seed 0 --variants resnet50_soft vit_s16_soft
    python baselines/two_stage_wb.py --seg wb  --seed 0 --variants resnet50_soft vit_s16_soft   # WB-adapted stage 1

Preprocessing = the HPU-Net WB test path (loader.WholeBodyTestDataset via loader.get_dataset, as main.py --phase test):
body/skin mask -> crop to the mask's bounding box -> rescale by 256 / (256 * patch_size_multiplier = 384) -> pad ->
256 x 256 tiles with stride 96 -> 8 test-time orientations (4 rotations x flip, the same transforms and inverse
transforms as main.LitModel.inference_wholebody) -> 2D cosine-window blending normalised by the summed window over ALL
tiles -> unpad -> mask. Colour: default = models trained WITHOUT colour constancy (color_constancy=None); --color-fix =
models trained with the revised pipeline (Shades-of-Gray colour constancy at test time, colour-fixed ROI classifier).

Stage 1 (lesion area): per tile sigmoid(DeepLabV3 logit), averaged over the 8 orientations -> window-blended photo
lesion probability -> lesion = probability > 0.5 inside the body mask -> lesion fraction of the body mask -> continuous
utils.area2score (as the HPU-Net, whose fraction is also taken over the mask pixels).

Stage 2 (severity): per tile the classifier's 4 signs x 4 grades softmax, averaged over the 8 orientations
(orientation-invariant output). Photo-level grade distribution per sign:
  lw (lesion-weighted, PRIMARY): tile k gets weight w_k = sum over predicted lesion pixels p in its footprint of
      window_k(p) / sum_j window_j(p). sum_k w_k = number of lesion pixels, so this is exactly the mean over the photo's
      predicted lesion pixels of the window-blended per-pixel distribution (the analogue of HPU-Net rule b: severity =
      mean over lesional pixels).
  uw (unweighted): arithmetic mean over the tiles that contain >= 1 predicted lesion pixel.
  If a photo has no predicted lesion pixel, both fall back to the body-pixel-weighted mean (severity is zeroed anyway,
  see below).
Soft variant: T = --mc-n (32) i.i.d. grades per sign from the photo distribution (signs independent, as
two_stage.evaluate). Severity is set to 0 when the area score is 0 (area < 1 %), as utils.cal_EASI rule (b) does for the
HPU-Net on WB. EASI_t = area score x severity_t per sign; photo AI-EASI = sum over signs (mean over T in easi.csv).

Tiles that contain no body-mask pixel are skipped: they only cover pixels that are masked out afterwards and carry no
lesion weight, so skipping them is exact (the window normaliser is still accumulated over all tiles).

Outputs (--out, default runs/results/two_stage_wb), <tag> = roiseg | wbseg, <name> = 20_int | 20_ext |
20_ext_whole_holdout | 20_ext_whole_selected | 21_ext_child[_<split>], suffix _last (final-epoch weights = reporting rule):
  <tag>/seed<S>/<name>_last/maps/<stem>.npz            stage-1 maps for the pixel-labelled sets: lesion_prob (HW f16,
                                                       blended probability, 0 outside the mask), gt_lesion (HW f16),
                                                       area_frac -> read by analysis_wb/wb_eval.py pixel_eval
  <tag>_<variant>/seed<S>/<name>_last/tiles/<stem>.npz per-tile grade distributions (nA,4,4) f16, lesion weights w,
                                                       any-lesion flag, tile origin yx -> offline re-aggregation
  <tag>_<variant>_<agg>/seed<S>/<name>_last/           results.pkl (main.py layout: gt_area, gt_severity, gt_easi, area,
                                                       severity, easi, ged=0, area_frac, gt_area_frac, file_names),
                                                       easi.csv (per-sign EASI, mean over T; = main.py), predictions.csv
Existing results.pkl are skipped (re-runnable).

Seeds: the stage-2 classifier of seed S is paired with the stage-1 model of seed S (two_stage.py convention).
--seg roi: runs/baselines/two_stage/seg/seed<S>/<ckpt>.pt; --seg wb: runs/baselines/two_stage_wb/seg_wb/seed<S>/<ckpt>.pt
(baselines/two_stage_wb_seg_train.py). The classifier is always the ROI-trained runs/baselines/two_stage/<variant>/
seed<S>/cls/<ckpt>.pt. Variants whose checkpoint does not exist for the seed (e.g. vit_s16_soft seed 3) are skipped.
See baselines/README.md.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import baselines.two_stage as TS  # noqa: E402  (read-only import; chdirs to the repo root)
from loader import PATCH_SIZE_MULTIPLIER, get_dataset  # noqa: E402  (read-only import)
from utils import area2score  # noqa: E402

SIGNS = TS.SIGNS
NG = TS.NUM_GRADES
MAP_SETS = ("20_ext_whole", "21_ext_child")  # datasets with pixel lesion labels -> stage-1 maps are saved
AGGS = ("lw", "uw")


def cosine_window(n=256):
    """Same 2D window as main.LitModel.__init__ (normalised by its mean)."""
    w = scipy.signal.windows.get_window("cosine", n)
    w = w / np.average(w)
    return torch.from_numpy(np.outer(w, w)).float()


def parse_spec(spec):
    """'DS[:SPLIT]' (as scripts_rev/wb_test.sh) -> (dataset, split, name)."""
    ds, _, split = spec.partition(":")
    return ds, (split or None), ds + (f"_{split}" if split else "")


@torch.no_grad()
def infer_photo(batch, seg_model, cls_models, window, args, device):
    """Stage-1 map and per-tile stage-2 distributions of one photo (batch size 1)."""
    patches = batch["patches"][0]  # Ny Nx 3 256 256
    mask = batch["mask"][0][0].bool()  # H W (unpadded, model scale)
    pad = np.asarray(batch["pad_width"][0])  # 3 x 2
    ny, nx = patches.shape[:2]
    step = args.step
    Hp, Wp = (ny - 1) * step + 256, (nx - 1) * step + 256
    H, W = mask.shape
    assert Hp == H + pad[0, 0] + pad[0, 1] and Wp == W + pad[1, 0] + pad[1, 1], (Hp, Wp, H, W, pad)
    ys, xs = pad[0, 0], pad[1, 0]  # unpadded region = [ys:ys+H, xs:xs+W]

    mask_pad = torch.zeros((Hp, Wp), dtype=torch.bool)
    mask_pad[ys : ys + H, xs : xs + W] = mask
    org = [((p // nx) * step, (p % nx) * step) for p in range(ny * nx)]
    active = [p for p, (y, x) in enumerate(org) if mask_pad[y : y + 256, x : x + 256].any()]
    tiles = patches.reshape((-1,) + patches.shape[2:])[active]  # nA 3 256 256
    nA = len(active)

    seg_acc = torch.zeros((nA, 256, 256), device=device)
    cls_acc = {n: torch.zeros((nA, TS.NUM_SIGNS, NG), device=device) for n in cls_models}
    orients = [(rot, flip) for rot in range(4) for flip in (True, False)][: args.n_orient]
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else dict(device_type="cpu", enabled=False)
    for rot, flip in orients:
        for i in range(0, nA, args.tile_batch):
            x = tiles[i : i + args.tile_batch].to(device, non_blocking=True)
            x = torch.rot90(x, rot, dims=(2, 3))
            if flip:
                x = torch.flip(x, dims=(3,))
            with torch.autocast(**amp):
                s = seg_model(x)
                c = {n: m(x) for n, m in cls_models.items()}
            p = torch.sigmoid(s.float())[:, 0]  # B H W
            if flip:
                p = torch.flip(p, dims=(2,))
            seg_acc[i : i + len(x)] += torch.rot90(p, -rot, dims=(1, 2))
            for n in cls_models:
                cls_acc[n][i : i + len(x)] += torch.softmax(c[n].float(), -1)
    seg_acc /= len(orients)
    for n in cls_acc:
        cls_acc[n] /= len(orients)

    # window blending (normaliser over ALL tiles, as main.py)
    win = window.to(device)
    norm = torch.zeros((Hp, Wp), device=device)
    for y, x in org:
        norm[y : y + 256, x : x + 256] += win
    prob = torch.zeros((Hp, Wp), device=device)
    for k, p in enumerate(active):
        y, x = org[p]
        prob[y : y + 256, x : x + 256] += win * seg_acc[k]
    prob = prob / norm
    mask_d = mask.to(device)
    prob_u = prob[ys : ys + H, xs : xs + W] * mask_d  # H W, 0 outside the mask
    lesion = (prob_u > 0.5) & mask_d
    n_mask = int(mask_d.sum())
    frac = float(lesion.sum()) / max(n_mask, 1)

    # tile weights for the severity aggregation
    les_pad = torch.zeros((Hp, Wp), device=device)
    les_pad[ys : ys + H, xs : xs + W] = lesion.float()
    body_pad = mask_pad.to(device).float()
    w_les, any_les, w_body = [], [], []
    for p in active:
        y, x = org[p]
        r = win / norm[y : y + 256, x : x + 256]
        lp = les_pad[y : y + 256, x : x + 256]
        w_les.append(float((lp * r).sum()))
        any_les.append(bool(lp.any()))
        w_body.append(float((body_pad[y : y + 256, x : x + 256] * r).sum()))
    return dict(prob=prob_u.half().cpu().numpy(), frac=frac, n_mask=n_mask, active=active, org=[org[p] for p in active],
                w_les=np.asarray(w_les), any_les=np.asarray(any_les), w_body=np.asarray(w_body),
                cls={n: v.cpu().numpy() for n, v in cls_acc.items()}, n_tiles=ny * nx)


def photo_distribution(P, w_les, any_les, w_body, agg):
    """P: nA x 4 x 4 tile distributions -> photo distribution 4 x 4 (see module docstring)."""
    if agg == "lw" and w_les.sum() > 0:
        w = w_les
    elif agg == "uw" and any_les.any():
        w = any_les.astype(np.float64)
    else:
        w = w_body if w_body.sum() > 0 else np.ones(len(P))
    d = (P.astype(np.float64) * w[:, None, None]).sum(0) / w.sum()
    return d / d.sum(-1, keepdims=True)


def load_models(args, device):
    seg_path = (Path(args.seg_root) / f"seed{args.seed}" / f"{args.ckpt}.pt") if args.seg_ckpt is None else Path(args.seg_ckpt)
    if args.seg == "wb" and args.seg_ckpt is None and not (seg_path.parent / "DONE").is_file():
        raise SystemExit(f"[two_stage_wb] {seg_path.parent} has no DONE file: the WB stage-1 fine-tune has not finished "
                         "(last.pt is rewritten every epoch)")
    seg = TS.SegNet(pretrained=False).to(device).eval()
    TS.load_state(seg, seg_path)
    cls = {}
    for v in args.variants:
        p = Path(args.cls_root) / v / f"seed{args.seed}" / "cls" / f"{args.ckpt}.pt"
        if not p.is_file():
            print(f"[two_stage_wb] skip {v}: no {p}", flush=True)
            continue
        backbone = v.rsplit("_", 1)[0]
        m = TS.ClsNet(backbone, pretrained=False).to(device).eval()
        TS.load_state(m, p)
        cls[v] = m
    return seg, seg_path, cls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg", choices=["roi", "wb"], required=True, help="stage-1 model: ROI-trained or WB-adapted")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variants", nargs="+", default=["resnet50_soft", "vit_s16_soft"])
    ap.add_argument("--ckpt", choices=["last", "best"], default="last", help="final epoch = reporting rule")
    ap.add_argument("--seg-root", default=None, help="default: runs/baselines/two_stage/seg (roi) or "
                                                     "runs/baselines/two_stage_wb/seg_wb (wb)")
    ap.add_argument("--seg-ckpt", default=None, help="explicit stage-1 checkpoint (overrides --seg-root/--ckpt)")
    ap.add_argument("--cls-root", default="runs/baselines/two_stage")
    ap.add_argument("--datasets", nargs="+",
                    default=["20_int", "20_ext", "20_ext_whole:holdout", "20_ext_whole:selected", "21_ext_child"])
    ap.add_argument("--out", default="runs/results/two_stage_wb")
    ap.add_argument("--mc-n", type=int, default=32)
    ap.add_argument("--step", type=int, default=96)
    ap.add_argument("--patch-size-multiplier", type=float, default=PATCH_SIZE_MULTIPLIER)
    ap.add_argument("--tile-batch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-orient", type=int, default=8, help="test-time orientations (8 = as the HPU-Net; <8 smoke tests only)")
    ap.add_argument("--max-photos", type=int, default=None, help="smoke tests only")
    ap.add_argument("--suffix", default=None, help="result-dir suffix (default _<ckpt>, i.e. _last)")
    ap.add_argument("--color-fix", action="store_true",
                    help="models trained with the revised colour pipeline (two_stage.py / two_stage_wb_seg_train.py "
                         "--color-fix): Shades-of-Gray colour constancy at test time; default roots two_stage_color*, "
                         "--out runs/results/two_stage_color_wb")
    args = ap.parse_args()
    if args.color_fix:
        if args.cls_root == "runs/baselines/two_stage":
            args.cls_root = "runs/baselines/two_stage_color"
        if args.out == "runs/results/two_stage_wb":
            args.out = "runs/results/two_stage_color_wb"
    if args.seg_root is None:
        pre = "two_stage_color" if args.color_fix else "two_stage"
        args.seg_root = f"runs/baselines/{pre}/seg" if args.seg == "roi" else f"runs/baselines/{pre}_wb/seg_wb"
    suffix = args.suffix if args.suffix is not None else f"_{args.ckpt}"
    tag = f"{args.seg}seg"
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    torch.set_float32_matmul_precision("high")
    seg_model, seg_path, cls_models = load_models(args, device)
    window = cosine_window()
    out = Path(args.out)

    for spec in args.datasets:
        ds_name, split, name = parse_spec(spec)
        dirs = {(v, a): out / f"{tag}_{v}_{a}" / f"seed{args.seed}" / f"{name}{suffix}" for v in cls_models for a in AGGS}
        todo = {k: d for k, d in dirs.items() if not (d / "results.pkl").is_file()}
        if not todo:
            print(f"[two_stage_wb] skip {name}: results exist", flush=True)
            continue
        ds = get_dataset(ds_name, step_size=args.step, split=split, patch_size_multiplier=args.patch_size_multiplier,
                         color_constancy="shades_of_gray" if args.color_fix else None)
        if args.max_photos:
            ds = Subset(ds, list(range(min(args.max_photos, len(ds)))))
        dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)
        save_maps = ds_name in MAP_SETS
        map_dir = out / tag / f"seed{args.seed}" / f"{name}{suffix}" / "maps"
        tile_dirs = {v: out / f"{tag}_{v}" / f"seed{args.seed}" / f"{name}{suffix}" / "tiles" for v in cls_models}
        if save_maps:
            map_dir.mkdir(parents=True, exist_ok=True)
        for d in tile_dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        # one RNG per (variant, aggregation), seeded 0 at the dataset start (as LitModel.on_test_start)
        gens = {k: torch.Generator().manual_seed(0) for k in dirs}
        R = {k: {f: [] for f in ("gt_area", "gt_severity", "gt_easi", "area", "severity", "easi", "ged", "area_frac",
                                  "gt_area_frac")} for k in dirs}
        rows = {k: [] for k in dirs}
        names = []
        t0 = time.time()
        for bi, batch in enumerate(dl):
            fn = batch["file_name"][0]
            stem = fn.rsplit(".", 1)[0]
            names.append(fn)
            r = infer_photo(batch, seg_model, cls_models, window, args, device)
            area_score = float(area2score(np.array([r["frac"]]))[0])
            # ground truth exactly as main.py test_step
            gt_area = batch["area"].float()  # B L
            grade = batch["grade"].float()  # B L' C
            gt_easi = (gt_area[:, :, None, None] * grade[:, None]).reshape(1, -1, grade.shape[-1]).numpy()
            gt_frac = batch["area_frac"].float().numpy() if "area_frac" in batch else np.full((1, 1), np.nan)
            if save_maps:
                np.savez_compressed(map_dir / f"{stem}.npz", lesion_prob=r["prob"],
                                    gt_lesion=batch["seg"][0].float().mean(0).half().numpy(),
                                    area=np.float32(area_score), area_frac=np.float32(r["frac"]))
            for v in cls_models:
                np.savez_compressed(tile_dirs[v] / f"{stem}.npz", P=r["cls"][v].astype(np.float16), w_les=r["w_les"],
                                    any_les=r["any_les"], w_body=r["w_body"], yx=np.asarray(r["org"], dtype=np.int32),
                                    frac=np.float32(r["frac"]), area=np.float32(area_score))
                for a in AGGS:
                    d = photo_distribution(r["cls"][v], r["w_les"], r["any_les"], r["w_body"], a)  # C x G
                    sev = torch.multinomial(torch.from_numpy(d).float(), args.mc_n, replacement=True,
                                            generator=gens[(v, a)]).T.float().numpy()  # T x C
                    sev = sev * (area_score > 0)
                    easi = area_score * sev
                    k = (v, a)
                    R[k]["gt_area"].append(gt_area.numpy())
                    R[k]["gt_severity"].append(grade.numpy())
                    R[k]["gt_easi"].append(gt_easi)
                    R[k]["area"].append(np.full((1, args.mc_n), area_score, np.float32))
                    R[k]["severity"].append(sev[None].astype(np.float32))
                    R[k]["easi"].append(easi[None].astype(np.float32))
                    R[k]["ged"].append(np.zeros(1, np.float32))
                    R[k]["area_frac"].append(np.full((1, args.mc_n), r["frac"], np.float32))
                    R[k]["gt_area_frac"].append(gt_frac)
                    row = {"file_name": fn, "pred_lesion_fraction": r["frac"], "pred_area_score": area_score,
                           "gt_lesion_fraction": float(gt_frac.ravel()[0]), "gt_area_score_mean": float(gt_area.mean()),
                           "n_tiles": r["n_tiles"], "n_active_tiles": len(r["active"]),
                           "n_lesion_tiles": int(r["any_les"].sum())}
                    for c, s in enumerate(SIGNS):
                        row[f"pred_sev_{s}"] = float(sev[:, c].mean())
                        row[f"pred_sev_sd_{s}"] = float(sev[:, c].std())
                        row[f"pred_expected_grade_{s}"] = float((d[c] * np.arange(NG)).sum())
                        row[f"pred_p_ge1_{s}"] = float(d[c, 1:].sum())
                        row[f"gt_sev_mean_{s}"] = float(grade[0, :, c].mean())
                        row[f"pred_easi_{s}"] = float(easi[:, c].mean())
                    row["pred_easi_total_mean"] = float(easi.sum(-1).mean())
                    row["gt_easi_total_mean"] = float(gt_easi[0].sum(-1).mean())
                    rows[k].append(row)
            print(f"[two_stage_wb] {name} {bi + 1}/{len(ds)} {stem[-8:]} tiles {len(r['active'])}/{r['n_tiles']} "
                  f"frac {r['frac']:.3f} ({time.time() - t0:.0f}s)", flush=True)

        for k, d in todo.items():
            d.mkdir(parents=True, exist_ok=True)
            res = {f: np.concatenate(v) for f, v in R[k].items()}
            res.update(file_names=list(names), lesion_threshold=None, area_mode="continuous")
            with open(d / "results.pkl", "wb") as f:
                pickle.dump(res, f)
            pd.DataFrame(res["easi"].mean(1), columns=SIGNS, index=names).to_csv(d / "easi.csv")
            pd.DataFrame(rows[k]).to_csv(d / "predictions.csv", index=False)
            with open(d / "args.json", "w") as f:
                json.dump(dict(vars(args), seg_ckpt_path=str(seg_path), variant=k[0], aggregation=k[1], dataset=name,
                               n=len(names), sec=round(time.time() - t0, 1)), f, indent=2)
        print(f"[two_stage_wb] {name}: {len(names)} photos, {time.time() - t0:.0f}s -> {out}/{tag}_*", flush=True)


if __name__ == "__main__":
    main()
