#!/usr/bin/env python
"""Per-pixel predictive maps and POOLED pixel GED for one or several checkpoints (analysis/pixel_analysis.py, figures).

Run from the repo root (relative data paths).

Several checkpoints, for example the seeds of one family, are pooled: K checkpoints × mc_n samples per image.
For deterministic models this is the K-member deep ensemble. Samples identical within a checkpoint get equal weight
in every V-statistic, so mc_n = 32 and mc_n = 1 give the same GED.

Inference follows main.py exactly:
  - model built from the cfg as in main.py;
  - weights loaded with LitModel.load_from_checkpoint;
  - test set from main.AtopyDataModule(cfg, dataset).setup(): same colour constancy and transforms as main.py test;
  - probs = LitModel.model.sample(img, mc_n); grades = probs.argmax(-1)  (= LitModel.inference_patch);
  - EASI from utils.cal_EASI(..., **LitModel.easi_kw), i.e. the cfg's test.severity_mode (override with --set);
  - GED from utils.generalized_energy_distance(gt, preds), with gt built as in LitModel.test_step;
  - torch.manual_seed(0) / np.random.seed(0) at the start, as in LitModel.on_test_start.
    Sampling is interleaved over checkpoints, so per-checkpoint samples are not bit-identical to results.pkl.
    For deterministic models they are identical up to CPU/GPU float differences (verified on 19_ext, 2 images).

Outputs in --out:
  maps/<stem>.npz, compressed, one per image:
    prob        uint8 (C,H,W,4)  mean over all samples of the model's class probabilities × 255 (predictive distribution)
    freq        uint8 (C,H,W,4)  fraction of samples whose argmax grade is k, × 255
    entropy     f16   (C,H,W)    entropy of `prob` per sign, in nats (computed before quantisation)
    grade_mean  f16   (C,H,W)    mean sampled grade
    grade_var   f16   (C,H,W)    variance of the sampled grade over all K × mc_n samples
    lesion_prob f16   (H,W)      fraction of samples with Σ_signs grade ≥ lesion_threshold (pooled)
    lesion_prob_ckpt f16 (K,H,W) the same, per checkpoint
    sample0     uint8 (K,C,H,W)  first sampled grade map of each checkpoint (for D9 structure metrics)
    masks       uint8 (2,H,W)    the 2 rater lesion masks
    grades      int8  (5,C)      the 5 raters' sign grades (GT map of combo a*5+s = masks[a] * grades[s])
  ged.csv: per image pooled GED, lesion-only pooled GED, per-checkpoint GED and per-checkpoint mean composite EASI.
  results_pooled.pkl: results.pkl layout with T = K × mc_n ('ged' = pooled pixel GED), plus 'ckpt_index' (T,) and 'file_names'.
  args.yaml

Examples:
  python scripts_rev/save_maps.py --cfg configs/roi_hpunet.yaml \\
      --checkpoint runs/logs/screen_hpunet_fixed_pre_color_b1e-1/seed{0,1,2}/checkpoints/last.ckpt \\
      --dataset 19_int --out runs/maps/screen_hpunet_fixed_pre_color_b1e-1/19_int
  CPU smoke test: add --device cpu --limit 2 --mc-n 2
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import cal_EASI, generalized_energy_distance, load_config  # noqa: E402


def apply_overrides(cfg, items):
    for item in items:
        key, _, value = item.partition("=")
        target = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = yaml.safe_load(value)
        print(f"[config override] {key} = {target[parts[-1]]!r}")
    return cfg


def build_model(cfg):
    """Identical to main.py's model construction."""
    from model.model import HierarchicalProbUNet

    model_kwargs = dict(
        latent_dims=cfg.model.latent_dims,
        in_channels=cfg.model.in_channels,
        num_classes=cfg.model.num_classes,
        loss_kwargs=dict(cfg.train.loss_kwargs),
        num_cuts=cfg.model.num_cuts,
        weights=cfg.model.weights,
        imbalance=cfg.model.imbalance,
        ablation_study=cfg.model.get("ablation_study", {}),
    )
    return HierarchicalProbUNet(**model_kwargs)


def load_litmodels(cfg_paths, ckpts, overrides, device):
    import main as M  # read-only import (classes only; main() runs under __main__)

    if len(cfg_paths) == 1:
        cfg_paths = cfg_paths * len(ckpts)
    assert len(cfg_paths) == len(ckpts), "--cfg: one config or one per checkpoint"
    lits, cfgs = [], []
    for cp, ck in zip(cfg_paths, ckpts):
        cfg = apply_overrides(load_config(cp), overrides)
        lit = M.LitModel.load_from_checkpoint(ck, model=build_model(cfg), cfg=cfg, map_location=device)
        lit.eval().to(device)
        lits.append(lit)
        cfgs.append(cfg)
    keys = [(c.get("color_constancy", None), c.test.get("severity_mode", "paper"), c.test.get("lesion_threshold", 2),
             c.test.get("area_mode", "continuous")) for c in cfgs]
    assert len(set(keys)) == 1, f"checkpoints disagree on colour constancy / EASI settings: {keys}"
    return lits, cfgs[0]


class Pool:
    """Accumulates the members (checkpoints / seeds) of one batch; writes npz maps, GED rows and results arrays."""

    KEYS = ["gt_area", "gt_severity", "gt_easi", "area", "severity", "easi", "ged", "ged_lesion", "area_frac"]

    def __init__(self, out, thr, save_npz=True):
        self.out, self.thr, self.save_npz = Path(out), thr, save_npz
        (self.out / "maps").mkdir(parents=True, exist_ok=True)
        self.R = {k: [] for k in self.KEYS}
        self.rows, self.names = [], []

    def start(self, seg, grade, gt_area):
        """seg BLHW (device), grade BL'C (device), gt_area BL (cpu)."""
        B, _, H, W = seg.shape
        C = grade.shape[-1]
        self.seg, self.grade = seg, grade
        self.gt = (seg.reshape((B, -1, 1, 1, H, W)) * grade.reshape((B, 1, -1, C, 1, 1))).reshape((B, -1, C, H, W))  # as test_step
        ga = gt_area.reshape(B, -1).float()
        self.gt_area = ga.numpy()
        self.gt_easi = (ga[:, :, None, None] * grade.cpu()[:, None, :, :]).reshape(B, -1, C).numpy()
        self.m = []

    def add(self, preds, prob_sum, area, severity, easi, frac):
        """preds: B T C H W integer grades; prob_sum: B C H W 4 class probabilities summed over the T samples."""
        gf = preds.float()
        self.m.append(dict(
            ged=generalized_energy_distance(self.gt, preds), preds=preds.to(torch.uint8), prob_sum=prob_sum.float(),
            freq_sum=torch.nn.functional.one_hot(preds.long(), 4).float().sum(1), g_sum=gf.sum(1), g2_sum=(gf**2).sum(1),
            les=(preds.sum(2) >= self.thr).float().mean(1), s0=preds[:, 0].to(torch.uint8),
            area=np.asarray(area), severity=np.nan_to_num(np.asarray(severity)), easi=np.asarray(easi), frac=np.asarray(frac)))

    def finish(self, file_names):
        m = self.m
        K = len(m)
        n = sum(x["preds"].shape[1] for x in m)
        pooled = torch.cat([x["preds"] for x in m], 1)  # B (K T) C H W
        ged = generalized_energy_distance(self.gt, pooled)
        lesion = (pooled.sum(2, keepdim=True) >= self.thr).float()
        ged_les = generalized_energy_distance(lesion, self.seg[:, :, None].float(), norm=1)
        p = sum(x["prob_sum"] for x in m) / n
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
        f = sum(x["freq_sum"] for x in m) / n
        gm = sum(x["g_sum"] for x in m) / n
        gv = (sum(x["g2_sum"] for x in m) / n - gm**2).clamp_min(0)
        lp = (pooled.sum(2) >= self.thr).float().mean(1)
        R = self.R
        R["gt_area"].append(self.gt_area)
        R["gt_severity"].append(self.grade.cpu().numpy())
        R["gt_easi"].append(self.gt_easi)
        for k_out, k_in in [("area", "area"), ("severity", "severity"), ("easi", "easi"), ("area_frac", "frac")]:
            R[k_out].append(np.concatenate([x[k_in] for x in m], 1))
        R["ged"].append(ged)
        R["ged_lesion"].append(ged_les)
        for i, fn in enumerate(file_names):
            self.names.append(fn)
            if self.save_npz:
                np.savez_compressed(
                    self.out / "maps" / f"{fn.split('.')[0]}.npz",
                    prob=(p[i] * 255).round().to(torch.uint8).cpu().numpy(),
                    freq=(f[i] * 255).round().to(torch.uint8).cpu().numpy(),
                    entropy=ent[i].half().cpu().numpy(),
                    grade_mean=gm[i].half().cpu().numpy(),
                    grade_var=gv[i].half().cpu().numpy(),
                    lesion_prob=lp[i].half().cpu().numpy(),
                    lesion_prob_ckpt=torch.stack([x["les"][i] for x in m]).half().cpu().numpy(),
                    sample0=torch.stack([x["s0"][i] for x in m]).cpu().numpy(),
                    masks=self.seg[i].to(torch.uint8).cpu().numpy(),
                    grades=self.grade[i].to(torch.int8).cpu().numpy(),
                    K=K, mc_n=m[0]["preds"].shape[1], lesion_threshold=self.thr,
                )
            row = dict(file=fn, ged_pooled=float(ged[i]), ged_lesion_pooled=float(ged_les[i]))
            for k in range(K):
                row[f"ged_ckpt{k}"] = float(m[k]["ged"][i])
                row[f"composite_mean_ckpt{k}"] = float(m[k]["easi"][i].sum(-1).mean())
            self.rows.append(row)
        self.m = []

    def save(self, extra, args):
        res = {k: np.concatenate(v) for k, v in self.R.items()}
        res.update(file_names=list(self.names), **extra)
        with open(self.out / "results_pooled.pkl", "wb") as fh:
            pickle.dump(res, fh)
        df = pd.DataFrame(self.rows)
        df.to_csv(self.out / "ged.csv", index=False)
        with open(self.out / "args.yaml", "w") as fh:
            yaml.safe_dump(vars(args), fh)
        K = len([c for c in df.columns if c.startswith("ged_ckpt")])
        return f"mean pooled GED {res['ged'].mean():.4f}; per member " + ", ".join(f"{df[f'ged_ckpt{k}'].mean():.4f}" for k in range(K))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", nargs="+", required=True, help="one config for all checkpoints, or one per checkpoint")
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--dataset", required=True, choices=["19_int", "19_ext"])
    ap.add_argument("--mc-n", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override, as in main.py")
    ap.add_argument("--device", default="cuda", help="cuda (index 0 of the visible GPUs) or cpu")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    ap.add_argument("--no-npz", action="store_true", help="GED/results only, no per-image maps")
    args = ap.parse_args()
    assert Path("data/'19/images").exists(), "run from the repo root"
    import main as M

    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    torch.set_float32_matmul_precision("high")
    lits, cfg = load_litmodels(args.cfg, args.checkpoint, args.set, device)
    K, T = len(lits), args.mc_n
    thr = lits[0].lesion_threshold
    dm = M.AtopyDataModule(cfg, args.dataset)
    dm.setup("test")
    ds = dm.test
    if args.limit:
        ds = torch.utils.data.Subset(ds, list(range(min(args.limit, len(ds)))))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    out = Path(args.out)
    print(f"[save_maps] {K} checkpoint(s) x {T} samples, {len(ds)} images of {args.dataset}, "
          f"colour_constancy={cfg.get('color_constancy', None)}, severity_mode={cfg.test.get('severity_mode', 'paper')}")

    torch.manual_seed(0)
    np.random.seed(0)
    pool = Pool(out, thr, save_npz=not args.no_npz)
    t0 = time.time()
    for batch in dl:
        img = batch["img"].to(device)
        pool.start(batch["seg"].to(device), batch["grade"].to(device), batch["area"])
        for lit in lits:
            with torch.no_grad():
                probs = lit.model.sample(img, T)  # B N C H W 4
            preds = probs.argmax(-1)  # B N C H W  (= LitModel.inference_patch)
            area, severity, easi, frac = cal_EASI(preds.flatten(3, 4), return_frac=True, **lit.easi_kw)
            pool.add(preds, probs.float().sum(1), area, severity, easi, frac)
            del probs
        pool.finish(batch["file_name"])
        print(f"[save_maps] {len(pool.names)}/{len(ds)} images, {time.time() - t0:.0f}s", flush=True)
    msg = pool.save(dict(ckpt_index=np.repeat(np.arange(K), T), checkpoints=list(args.checkpoint), mc_n=T, lesion_threshold=thr,
                         area_mode=lits[0].area_mode, severity_mode=cfg.test.get("severity_mode", "paper")), args)
    print(f"[save_maps] done: {msg}; {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
