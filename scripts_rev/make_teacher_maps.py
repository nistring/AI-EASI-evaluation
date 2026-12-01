#!/usr/bin/env python
"""Sign-grade maps of the ROI model ("teacher") for the whole-body lesion photographs (train.wb_lesion_source: masks_teacher).

Runs the ROI-trained teacher on SNUBH-adult whole-body photos exactly as at WB test time (WholeBodyTestDataset of
`20_ext_whole` + LitModel.inference_wholebody with test.wb_mc_chunk 8, as in scripts_rev/wb_test.sh: skin mask, colour constancy of the teacher config, crop to the skin
bounding box, rescale 256 / patch side, 256-px patches with stride test.step, 8 orientations x mc_n/8 samples,
cosine-window blending, argmax per sample) and saves one <stem>.npz per photo in the teacher's frame:

    grade_mean        (C, H, W) f16  MC-mean grade per sign (= save_maps grade_mean)
    grade_cond        (C, H, W) f16  mean grade over the samples in which the pixel is lesional (NaN where never)
    lesion_prob       (H, W)    f16  fraction of samples in which the pixel is lesional (sum of grades >= threshold)
    photo_lesion_mean (C,)      f32  mean grade over all lesional (sample, pixel) pairs, NaN if none (pixel-weighted;
                                   rule (b) instead averages each sample's lesion mean, weighting samples equally)
    gt_mask_mean      (C,)      f32  grade_mean averaged over the GT lesion-mask pixels (NaN if the mask is empty)
    gt_lesion         (H, W)    bool GT lesion mask (lesion_area & skin) in the teacher frame
    bbox              (4,)      int  y0, y1, x0, x1 of the skin bounding box in the raw photo (inclusive)
    raw_shape, area, severity, easi (per-sample EASI components), mc_n, lesion_threshold, checkpoint

loader.teacher_grade_map turns these into integer label maps (rule `lesion_conditional` by default).

    python scripts_rev/make_teacher_maps.py \
        --cfg configs/roi_hpunet.yaml \
        --checkpoint runs/logs/screen_hpunet_fixed_pre_color_b1e-1/seed0/checkpoints/last.ckpt \
        --split train --out runs/teacher_maps/hpunet_fixed_b1e-1_seed0_last

Resumable (existing npz are skipped). CPU check: --device cpu --mc-n 8 --photos <stem>.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)  # dataset paths in loader.py are relative to the repo root

import cv2  # noqa: E402

from loader import PATCH_SIZE_MULTIPLIER, get_dataset  # noqa: E402
from main import LitModel  # noqa: E402
from model.model import HierarchicalProbUNet  # noqa: E402
from utils import load_config  # noqa: E402


def build_model(cfg):
    return HierarchicalProbUNet(
        latent_dims=cfg.model.latent_dims,
        in_channels=cfg.model.in_channels,
        num_classes=cfg.model.num_classes,
        loss_kwargs=dict(cfg.train.loss_kwargs),
        num_cuts=cfg.model.num_cuts,
        weights=cfg.model.weights,
        imbalance=cfg.model.imbalance,
        ablation_study=cfg.model.get("ablation_study", {}),
    )


def skin_bbox(stem, root="data/'20 Ext. (SNUBH-adult)"):
    """Skin bounding box exactly as WholeBodyTestDataset (mask * (mask > 127), then any > 0)."""
    mask = cv2.imread(f"{root}/labels/skin_area/{stem}.png", 0)
    mask = mask * (mask > 127)
    xs, ys = mask.any(0).nonzero()[0], mask.any(1).nonzero()[0]
    return np.array([ys[0], ys[-1], xs[0], xs[-1]]), np.array(mask.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", required=True, help="teacher config (colour constancy / model / test settings)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="train", help="configs/splits/20_ext_whole_<split>.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mc-n", type=int, default=None, help="default: cfg.test.mc_n (must be divisible by 8)")
    ap.add_argument("--max-num-patches", type=int, default=32)
    ap.add_argument("--mc-chunk", type=int, default=8, help="test.wb_mc_chunk (memory-light WB inference); 0 = off")
    ap.add_argument("--photos", nargs="*", default=None, help="only these stems (debugging)")
    args = ap.parse_args()

    cfg = load_config(args.cfg)
    if args.mc_n is not None:
        cfg.test.mc_n = args.mc_n
    cfg.test.max_num_patches = args.max_num_patches
    cfg.test.wb_mc_chunk = args.mc_chunk or None
    assert cfg.test.mc_n % 8 == 0
    thr = cfg.test.get("lesion_threshold", 2)
    device = torch.device(args.device)

    lit = LitModel(build_model(cfg), cfg=cfg)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    lit.load_state_dict(state, strict=True)
    lit = lit.to(device).eval()

    ds = get_dataset(
        "20_ext_whole",
        step_size=cfg.test.step,
        split=args.split,
        color_constancy=cfg.get("color_constancy", None),
        patch_size_multiplier=cfg.test.get("patch_size_multiplier", PATCH_SIZE_MULTIPLIER),
    )
    os.makedirs(args.out, exist_ok=True)
    order = range(len(ds))
    if args.photos:
        want = set(args.photos)
        order = [i for i in order if ds.idx[i].split(".")[0] in want]
    num_classes = cfg.model.num_cuts + 1
    print(f"[teacher] {len(order)} photos, mc_n {cfg.test.mc_n}, device {device}, out {args.out}", flush=True)

    for n, i in enumerate(order):
        stem = ds.idx[i].split(".")[0]
        dest = os.path.join(args.out, f"{stem}.npz")
        if os.path.exists(dest):
            continue
        t0 = time.time()
        item = ds[i]
        batch = {
            "patches": item["patches"][None].to(device),
            "mask": torch.from_numpy(item["mask"])[None].to(device),
            "pad_width": torch.from_numpy(item["pad_width"])[None],
        }
        torch.manual_seed(0)
        np.random.seed(0)
        with torch.no_grad():
            area, severity, easi, preds = lit.inference_wholebody(batch, num_classes)  # preds NCHW (masked)
        # preds stay integer (uint8 with wb_mc_chunk): sums promote to int64 without a full-size float copy
        lesional = preds.sum(1) >= thr  # NHW
        n_les = lesional.sum(0)  # HW
        les_grades = (preds * lesional[:, None]).sum(0).float()  # CHW
        grade_cond = torch.where(n_les[None] > 0, les_grades / n_les.clamp_min(1)[None], torch.full_like(les_grades, float("nan")))
        grade_mean = preds.sum(0).float() / preds.shape[0]  # CHW
        tot = lesional.sum()
        photo_lesion_mean = (les_grades.sum((1, 2)) / tot).cpu().numpy() if tot > 0 else np.full(preds.shape[1], np.nan)
        gt = torch.from_numpy(item["seg"][0]).to(device)  # HW (lesion_area & skin, teacher frame)
        gt_mask_mean = grade_mean[:, gt].mean(1).cpu().numpy() if gt.any() else np.full(preds.shape[1], np.nan)
        bbox, raw_shape = skin_bbox(stem)
        frame = (bbox[1] - bbox[0] + 1, bbox[3] - bbox[2] + 1)
        dsize = (int(frame[1] / ds.patch_size * 256), int(frame[0] / ds.patch_size * 256))
        assert tuple(preds.shape[2:]) == dsize[::-1] == item["mask"].shape[1:], (preds.shape, dsize, item["mask"].shape)
        if os.path.exists(dest):  # another concurrent run finished this photo meanwhile
            continue
        # atomic and concurrency-safe: unique temp name per process; a reader never sees a partial file, and two
        # concurrent runs never share a temp file (the later rename just replaces an identical-content result)
        tmp = f"{dest[:-4]}.tmp{os.getpid()}_{time.time_ns()}.npz"
        np.savez_compressed(
            tmp,
            grade_mean=grade_mean.half().cpu().numpy(),
            grade_cond=grade_cond.half().cpu().numpy(),
            lesion_prob=(n_les.float() / preds.shape[0]).half().cpu().numpy(),
            photo_lesion_mean=np.asarray(photo_lesion_mean, dtype=np.float32),
            gt_mask_mean=np.asarray(gt_mask_mean, dtype=np.float32),
            gt_lesion=item["seg"][0],
            bbox=bbox,
            raw_shape=raw_shape,
            area=area[0],
            severity=severity[0],
            easi=easi[0],
            mc_n=cfg.test.mc_n,
            lesion_threshold=thr,
            checkpoint=os.path.abspath(args.checkpoint),
        )
        try:
            os.replace(tmp, dest)
        except FileNotFoundError:  # temp file vanished (should not happen with unique names); keep going
            print(f"[teacher] WARNING: temp file for {stem} disappeared; skipped", flush=True)
        gt_cov = float(lesional.float().mean(0)[gt].mean()) if gt.any() else float("nan")
        print(f"[teacher] {n + 1}/{len(order)} {stem} {tuple(preds.shape[2:])} EASI {easi[0].sum(-1).mean():.2f} "
              f"lesion-prob in GT mask {gt_cov:.2f} ({time.time() - t0:.0f}s)", flush=True)
    missing = [ds.idx[i].split(".")[0] for i in order if not os.path.exists(os.path.join(args.out, ds.idx[i].split(".")[0] + ".npz"))]
    if missing:
        raise SystemExit(f"[teacher] {len(missing)} maps still missing, e.g. {missing[:3]}; re-run")
    if not args.photos:
        with open(os.path.join(args.out, "DONE"), "w") as f:
            f.write(f"{args.checkpoint}\nsplit={args.split} mc_n={cfg.test.mc_n} photos={len(order)}\n")
    print("[teacher] done", flush=True)


if __name__ == "__main__":
    main()
