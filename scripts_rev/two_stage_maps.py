#!/usr/bin/env python
"""Pooled maps and pixel GED for the two-stage baseline (several seeds pooled), in the same output format as
scripts_rev/save_maps.py (maps/<stem>.npz, ged.csv, results_pooled.pkl).

Run from the repo root.

Inference copies baselines/two_stage.py `evaluate` (imported read-only):
  - stage 1 SegNet → mask (sigmoid > 0.5);
  - stage 2 ClsNet → per-sign grade probabilities. Soft labels: T multinomial samples per sign; hard: argmax repeated T times;
  - each sample's grades are painted uniformly onto the mask;
  - same test dataset call (loader.get_dataset defaults) and the same seed 0 at the start.
Per-pixel class probability = the classifier's grade distribution inside the mask and grade 0 outside.
`--ckpt last` = final-epoch weights (the reporting rule). `--ckpt best` loads the same best.pt checkpoints as the per-seed
evaluations in runs/baselines/two_stage/<variant>/seed*/results/, but its numbers are not bit-identical to them: one RNG
stream is shared by all pooled seeds, so the soft-label severity samples differ.

Example:
  python scripts_rev/two_stage_maps.py --variant resnet50_soft --seeds 0 1 2 --ckpt last --root runs/baselines/two_stage_color \
      --color-fix --seg-raters --dataset 19_int --out runs/maps/two_stage_rater_resnet50_soft_last/19_int
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts_rev"))

import baselines.two_stage as TS  # noqa: E402  (read-only import; it chdirs to the repo root)
from save_maps import Pool  # noqa: E402
from utils import area2score  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, help="e.g. resnet50_soft, vit_s16_soft, resnet50_hard")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--ckpt", choices=["best", "last"], default="last")
    ap.add_argument("--root", default="runs/baselines/two_stage")
    ap.add_argument("--dataset", required=True, choices=["19_int", "19_ext"])
    ap.add_argument("--mc-n", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--color-fix", action="store_true", help="models trained with two_stage.py --color-fix "
                    "(test images get Shades-of-Gray colour constancy); use with --root runs/baselines/two_stage_color")
    ap.add_argument("--seg-raters", action="store_true",
                    help="use the per-rater segmenters <root>/seg_r0 and seg_r1 (two_stage.py --seg-target rater0/1) "
                         "instead of the union segmenter; sample t uses rater t %% 2's mask")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-npz", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    backbone, labels = args.variant.replace("_scratch", "").rsplit("_", 1)
    scratch = "_scratch" if args.variant.endswith("_scratch") else ""
    members = []
    for s in args.seeds:
        segs = []
        for sub in (["seg_r0", "seg_r1"] if args.seg_raters else ["seg"]):
            seg = TS.SegNet(pretrained=False).to(device).eval()
            TS.load_state(seg, Path(args.root) / f"{sub}{scratch}" / f"seed{s}" / f"{args.ckpt}.pt")
            segs.append(seg)
        seg = segs
        cls = TS.ClsNet(backbone, pretrained=False).to(device).eval()
        TS.load_state(cls, Path(args.root) / args.variant / f"seed{s}" / "cls" / f"{args.ckpt}.pt")
        members.append((seg, cls))
    T = args.mc_n
    ds = TS.subset(TS.get_dataset(args.dataset, **TS.color_kwargs(args)), args.limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    torch.manual_seed(0)
    np.random.seed(0)
    pool = Pool(args.out, thr=2, save_npz=not args.no_npz)
    t0 = time.time()
    for batch in dl:
        img = batch["img"].to(device)
        seg_t = batch["seg"].to(device)
        grade = batch["grade"].to(device)
        pool.start(seg_t, grade, batch["area"])
        B, _, H, W = seg_t.shape
        C = grade.shape[-1]
        for seg_models, cls_model in members:
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                masks = [torch.sigmoid(m(img).float()) > 0.5 for m in seg_models]  # each B1HW
                cls_logits = cls_model(img)
            k = len(masks)
            mask_t = torch.stack([masks[t % k] for t in range(T)], 1)  # B T 1 H W: sample t uses segmenter t % k
            frac_t = mask_t.float().mean((2, 3, 4)).cpu().numpy()  # B T
            area_t = np.asarray(area2score(frac_t.copy(), "continuous"), dtype=np.float32)  # B T
            probs = torch.softmax(cls_logits.float(), -1)  # B C 4
            if labels == "hard":
                sev = probs.argmax(-1)[:, None, :].expand(B, T, C)
            else:
                sev = torch.multinomial(probs.reshape(-1, TS.NUM_GRADES), T, replacement=True).reshape(B, C, T).permute(0, 2, 1)
            sev_np = sev.float().cpu().numpy()
            area = area_t
            easi = area[:, :, None] * sev_np
            preds = (mask_t.long() * sev.reshape(B, T, C, 1, 1).long()).contiguous()  # B T C H W
            pix = probs if labels == "soft" else torch.nn.functional.one_hot(probs.argmax(-1), 4).float()
            bg = torch.zeros_like(pix)
            bg[..., 0] = 1
            m = torch.stack([mk.float() for mk in masks]).mean(0)[:, 0, None, :, :, None]  # B 1 H W 1 (mean over segmenters)
            prob_map = m * pix[:, :, None, None, :] + (1 - m) * bg[:, :, None, None, :]  # B C H W 4
            pool.add(preds, prob_map * T, area, sev_np, easi, frac_t)
        pool.finish(batch["file_name"])
        print(f"[two_stage_maps] {len(pool.names)}/{len(ds)} images, {time.time() - t0:.0f}s", flush=True)
    msg = pool.save(dict(ckpt_index=np.repeat(np.arange(len(members)), T), checkpoints=[f"{args.variant}/seed{s}/{args.ckpt}" for s in args.seeds],
                         mc_n=T, lesion_threshold=2, area_mode="continuous", severity_mode="two_stage"), args)
    print(f"[two_stage_maps] done: {msg}; {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
