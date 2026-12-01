#!/usr/bin/env python
"""Evaluation of the zero-shot segmentation foundation models (SAM 3, BiomedParse v1) against the proposed model and the
two-stage segmenter (comparison with existing methods; whole-body false positives). CPU only, atopy env.

The protocol is pre-registered in <analysis-root>/foundation_seg/PREREGISTRATION.md, which is copied verbatim into the report.
Inputs: baselines/foundation_seg.py outputs (<results>/<model>/<ds>/maps/*.npz) plus the comparator maps
(runs/maps/<model>/<ds>/maps for ROI; main.py / two_stage_wb maps for WB).

  python analysis/foundation_seg_eval.py                       # -> runs/analysis/foundation_seg/{REPORT.md, *.csv}
  python analysis/foundation_seg_eval.py --results <dir> --out <dir>                   # e.g. on the smoke-test outputs

--analysis-root (default runs/analysis) holds the inputs written by other scripts: qualitative/private_id_map.csv (anonymous
WBxx photo IDs) and foundation_seg/PREREGISTRATION.md.

ROI: Dice / IoU vs mask rater M1, M2, union and intersection (256x256 frame of the comparator maps); area score
(utils.area2score, continuous) MAE / bias vs the mean of the 2 raters' area scores and vs each rater; annotation-convention
analysis on all images and on the inter-rater Dice < 0.50 subset (pre-registered threshold); paired bootstrap / Wilcoxon of the
primary foundation model vs the proposed model and vs two-stage. ROI comparators: the proposed model and the two-stage pipeline
with one segmenter per mask rater (pooled maps of scripts_rev/two_stage_maps.py --seg-raters). WB: wb_eval.pixel_counts /
pixel_metrics inside the skin mask on the 82 holdout photos (anonymised WBxx IDs only). Tables only: roi_per_image.csv,
roi_summary.csv, roi_convention.csv, roi_paired.csv, wb_per_photo.csv, wb_summary.csv and REPORT.md (no figures).
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis_wb"))
import wb_eval as W  # noqa: E402  (read-only import; chdirs to the repo root)
from utils import area2score  # noqa: E402

DATASETS = {"19_int": "Internal (SNU)", "19_ext": "External (SNUBH)"}
THR_LOWDICE = 0.50
SEED = 20261117
N_BOOT = 2000
FOUNDATION = {  # model -> (label, primary prompt, primary WB mode)
    "sam3": ("SAM 3", "eczema", "full"),
    "biomedparse": ("BiomedParse v1", "lesion", "tiled"),
}
ROI_COMPARATORS = [  # (label, runs/maps dir, role); the first one also supplies the rater masks
    ("Proposed: ordinal HPU-Net", "screen_hpunet_fixed_pre_color_b1e-1", "comparator (primary)"),  # corrected HPU-Net, beta 0.1
    # two-stage, revised colour pipeline, one segmenter per mask rater (scripts_rev/two_stage_maps.py --seg-raters)
    ("Two-stage ResNet-50 soft, per-rater segmenters", "two_stage_rater_resnet50_soft_last", "comparator (primary)"),
]
PRIMARY_COMPARATORS = [lab for lab, _, _ in ROI_COMPARATORS]  # paired comparison; the bootstrap generator is shared in this order
WB_COMPARATORS = [  # (label, glob of maps dirs; several dirs = seed ensemble of lesion_prob)
    ("paper WB model (v9)", "runs/results/wb_paper_ref/0.0_whole_v0/20_ext_whole_holdout_last/maps"),
    # proposed = corrected HPU-Net WB fine-tune; two-stage = revised colour pipeline (two_stage_color_wb); seeds 0-2 each
    ("Proposed WB model (seed ensemble)", "runs/results/wb_hpunet_fixed_b1e-1_w1a_masks_teacher/seed[012]/20_ext_whole_holdout_last/maps"),
    ("Two-stage WB-seg stage 1 (seed ensemble)", "runs/results/two_stage_color_wb/wbseg/seed[012]/20_ext_whole_holdout_last/maps"),
]
ANALYSIS = REPO / "runs" / "analysis"  # --analysis-root: qualitative/private_id_map.csv, foundation_seg/PREREGISTRATION.md
SNUBH = REPO / "data" / "'20 Ext. (SNUBH-adult)"


# ----------------------------------------------------------------------------------------------------------- metrics
def dice_iou(p, g):
    inter, s, u = (p & g).sum(), p.sum() + g.sum(), (p | g).sum()
    return (2 * inter / s if s else 1.0), (inter / u if u else 1.0), int(inter), int(s), int(u)


def roi_row(pred, m1, m2):
    r = {}
    for name, g in (("m1", m1), ("m2", m2), ("union", m1 | m2), ("inter", m1 & m2)):
        d, j, inter, s, u = dice_iou(pred, g)
        r.update({f"dice_{name}": d, f"iou_{name}": j, f"_inter_{name}": inter, f"_sum_{name}": s, f"_union_{name}": u})
    frac = pred.mean()
    a = float(area2score(np.array([frac]))[0])
    a1, a2 = (float(area2score(np.array([m.mean()]))[0]) for m in (m1, m2))
    r.update(pred_frac=frac, area=a, area_m1=a1, area_m2=a2, area_gt=(a1 + a2) / 2, frac_gt=(m1.mean() + m2.mean()) / 2)
    return r


def boot_ci(d, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    b = d[idx].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


# --------------------------------------------------------------------------------------------------------------- ROI
def foundation_variants(model, z):
    """(prompt, variant, role, bool mask HxW list) from one foundation npz."""
    prompts = [str(p) for p in z["prompts"]]
    prim = FOUNDATION[model][1]
    out = []
    for k, p in enumerate(prompts):
        role = "primary" if p == prim else ("sensitivity" if model == "sam3" else "exploratory")
        out.append((p, "default", role, z["mask"][k]))
        if "sem_mask" in z:
            out.append((p, "semantic head", "exploratory", z["sem_mask"][k]))
        if model == "biomedparse" and p == "lesion" and "pval" in z:
            gated = z["mask"][k] if np.nan_to_num(z["pval"][k], nan=1.0) >= 0.05 else np.zeros_like(z["mask"][k])
            out.append((p, "existence-gated p>=0.05", "secondary", gated))
    return out


def native_area(d, ds):
    f = REPO / "runs" / "maps" / d / ds / "results_pooled.pkl"
    if not f.exists():
        return {}
    r = pd.read_pickle(f)
    return dict(zip([n.rsplit(".", 1)[0] for n in r["file_names"]], np.asarray(r["area"], float).mean(1)))


def roi_eval(results, models):
    rows = []
    for ds in DATASETS:
        ref_dir = REPO / "runs" / "maps" / ROI_COMPARATORS[0][1] / ds / "maps"
        fdirs = {m: Path(results) / m / ds / "maps" for m in models}
        stems = None
        for m, d in fdirs.items():
            s = {p.stem for p in d.glob("*.npz")}
            if s:
                stems = s if stems is None else stems & s
        if not stems:
            continue
        stems = sorted(stems & {p.stem for p in ref_dir.glob("*.npz")})
        nat = {lab: native_area(d, ds) for lab, d, _ in ROI_COMPARATORS}
        for s in stems:
            masks = np.load(ref_dir / f"{s}.npz")["masks"].astype(bool)
            m1, m2 = masks
            hd, hj, *_ = dice_iou(m1, m2)
            base = dict(dataset=ds, file=s, rater_dice=hd, rater_iou=hj)
            for lab, d, role in ROI_COMPARATORS:
                f = REPO / "runs" / "maps" / d / ds / "maps" / f"{s}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                assert (z["masks"].astype(bool) == masks).all(), (lab, s)
                pred = z["lesion_prob"].astype(np.float32) >= 0.5
                rows.append(dict(base, model=lab, prompt="-", variant="lesion_prob>=0.5", role=role,
                                 native_area=nat[lab].get(s, np.nan), **roi_row(pred, m1, m2)))
            for m, d in fdirs.items():
                f = d / f"{s}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                for p, v, role, pred in foundation_variants(m, z):
                    assert pred.shape == m1.shape, (m, s, pred.shape)
                    rows.append(dict(base, model=FOUNDATION[m][0], prompt=p, variant=v, role=role, native_area=np.nan,
                                     **roi_row(pred.astype(bool), m1, m2)))
    return pd.DataFrame(rows)


def roi_summary(P):
    out = []
    for key, g in P.groupby(["dataset", "model", "prompt", "variant", "role"], sort=False):
        r = dict(zip(["dataset", "model", "prompt", "variant", "role"], key), n=len(g))
        for t in ("m1", "m2", "union", "inter"):
            r[f"dice_{t}"] = g[f"dice_{t}"].mean()
            r[f"iou_{t}"] = g[f"iou_{t}"].mean()
            r[f"dice_{t}_micro"] = 2 * g[f"_inter_{t}"].sum() / max(g[f"_sum_{t}"].sum(), 1)
        e = g.area - g.area_gt
        r.update(area_MAE=e.abs().mean(), area_bias=e.mean(), frac_MAE=(g.pred_frac - g.frac_gt).abs().mean(),
                 pred_frac=g.pred_frac.mean(), gt_frac=g.frac_gt.mean(), empty_pred=(g.pred_frac == 0).mean())
        if g.native_area.notna().any():
            r["native_area_MAE"] = (g.native_area - g.area_gt).abs().mean()
        r["rater_dice"] = g.rater_dice.mean()
        out.append(r)
    return pd.DataFrame(out)


def roi_convention(P):
    out = []
    for key, g in P.groupby(["dataset", "model", "prompt", "variant", "role"], sort=False):
        for subset, sel in (("all", np.ones(len(g), bool)), (f"rater Dice < {THR_LOWDICE}", g.rater_dice.values < THR_LOWDICE)):
            h = g[sel]
            if not len(h):
                continue
            out.append(dict(zip(["dataset", "model", "prompt", "variant", "role"], key), subset=subset, n=len(h),
                            dice_vs_m1=h.dice_m1.mean(), dice_vs_m2=h.dice_m2.mean(),
                            area_MAE_vs_m1=(h.area - h.area_m1).abs().mean(), area_MAE_vs_m2=(h.area - h.area_m2).abs().mean(),
                            area_bias_vs_m1=(h.area - h.area_m1).mean(), area_bias_vs_m2=(h.area - h.area_m2).mean(),
                            frac_m1=h.area_m1.mean(), frac_pred=h.pred_frac.mean()))
    # human reference: M1 area vs M2 area
    for ds, g in P[P.model == ROI_COMPARATORS[0][0]].groupby("dataset"):
        for subset, sel in (("all", np.ones(len(g), bool)), (f"rater Dice < {THR_LOWDICE}", g.rater_dice.values < THR_LOWDICE)):
            h = g[sel]
            out.append(dict(dataset=ds, model="rater M1 vs rater M2", prompt="-", variant="-", role="human reference", subset=subset,
                            n=len(h), dice_vs_m1=1.0, dice_vs_m2=h.rater_dice.mean(), area_MAE_vs_m2=(h.area_m1 - h.area_m2).abs().mean(),
                            area_bias_vs_m2=(h.area_m1 - h.area_m2).mean()))
    return pd.DataFrame(out)


def roi_paired(P):
    rng = np.random.default_rng(SEED)
    out = []
    for ds in DATASETS:
        for m, (lab, prim, _) in FOUNDATION.items():
            a = P[(P.dataset == ds) & (P.model == lab) & (P.prompt == prim) & (P.variant == "default")].set_index("file")
            if not len(a):
                continue
            for comp in PRIMARY_COMPARATORS:
                b = P[(P.dataset == ds) & (P.model == comp)].set_index("file")
                f = a.index.intersection(b.index)
                if not len(f):
                    continue
                for metric, x, y in (("Dice vs union", a.loc[f, "dice_union"], b.loc[f, "dice_union"]),
                                     ("|area-score error|", (a.loc[f, "area"] - a.loc[f, "area_gt"]).abs(),
                                      (b.loc[f, "area"] - b.loc[f, "area_gt"]).abs())):
                    d = (x - y).values
                    lo, hi = boot_ci(d, rng)
                    p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
                    out.append(dict(dataset=ds, foundation=f"{lab} ({prim})", comparator=comp, metric=metric, n=len(f),
                                    foundation_mean=x.mean(), comparator_mean=y.mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi, wilcoxon_p=p))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------------------- WB
def anon_map():
    with open(ANALYSIS / "qualitative" / "private_id_map.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["anon_photo"]: r["file_stem"] for r in rows}, {r["anon_photo"]: r["anon_group"] for r in rows}


def wb_gt(stem, shape):
    """GT lesion in the WholeBodyTestDataset frame (lesion_area crop, resize, threshold 127, AND skin)."""
    m = cv2.imread(str(SNUBH / "labels" / "skin_area" / f"{stem}.png"), 0)
    m = m * (m > 127)
    xs, ys = m.any(0).nonzero()[0], m.any(1).nonzero()[0]
    seg = cv2.imread(str(SNUBH / "labels" / "lesion_area" / f"{stem}.png"), 0)[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    seg = cv2.threshold(cv2.resize(seg, (shape[1], shape[0])), 127, 255, cv2.THRESH_BINARY)[1] > 0
    return seg & W.skin_frame(stem, shape)


def exact_prob(q, mask):
    """uint8 probability made consistent with the stored exact binary mask (prob >= 0.5 <=> mask)."""
    p = q.astype(np.float32) / 255
    return np.where(mask, np.maximum(p, 0.5), np.minimum(p, 0.4999))


def wb_comparator_maps():
    out = []
    for lab, g in WB_COMPARATORS:
        dirs = sorted(glob.glob(str(REPO / g)))
        if dirs:
            out.append((lab, dirs))
    return out


def wb_eval(results, models):
    a2s, a2g = anon_map()
    fdirs = {m: Path(results) / m / "wb_holdout" / "maps" for m in models}
    ids = sorted(set().union(*[{p.stem for p in d.glob("*.npz")} for d in fdirs.values()]))
    comps = wb_comparator_maps()
    rows = []
    for i in ids:
        stem = a2s[i]
        zs = {m: np.load(d / f"{i}.npz") for m, d in fdirs.items() if (d / f"{i}.npz").exists()}
        shape = tuple(next(iter(zs.values()))["frame_shape"])
        skin = W.skin_frame(stem, shape)
        gt = wb_gt(stem, shape)
        base = dict(photo=i, group=a2g.get(i, ""))
        for lab, dirs in comps:
            files = [Path(d) / f"{stem}.npz" for d in dirs if (Path(d) / f"{stem}.npz").exists()]
            if not files:
                continue
            zz = [np.load(f) for f in files]
            prob = np.mean([z["lesion_prob"].astype(np.float32) for z in zz], 0)
            assert prob.shape == shape, (lab, i, prob.shape, shape)
            if not ((zz[0]["gt_lesion"].astype(np.float32) >= 0.5) == gt).all():  # same GT frame as the comparators
                raise SystemExit(f"GT frame mismatch for {i} vs {lab}")
            c = W.pixel_counts(prob, gt.astype(np.float32), skin)
            rows.append(dict(base, model=lab, prompt="-", mode="-", variant="lesion_prob>=0.5", role="comparator", n_seeds=len(files),
                             **c, **W.pixel_metrics(c)))
        for m, z in zs.items():
            lab, prim, pmode = FOUNDATION[m]
            prompts = [str(p) for p in z["prompts"]]
            for mode in ("full", "tiled"):
                if f"{mode}_prob" not in z:
                    continue
                kinds = [("default", f"{mode}_prob", f"{mode}_mask", None)]
                if f"{mode}_sem_prob" in z:
                    kinds.append(("semantic head", f"{mode}_sem_prob", f"{mode}_sem_mask", None))
                if f"{mode}_gated_prob" in z:
                    kinds.append(("existence-gated p>=0.05", f"{mode}_gated_prob", f"{mode}_gated_mask", 0))
                for v, kp, km, only in kinds:
                    for k, p in enumerate(prompts):
                        if only is not None and k != only:
                            continue
                        if v == "default" and p == prim and mode == pmode:
                            role = "primary"
                        elif v == "default" and p == prim:
                            role = "secondary (other mode)"
                        elif v.startswith("existence"):
                            role = "secondary"
                        elif v == "default":
                            role = "sensitivity" if m == "sam3" else "exploratory"
                        else:
                            role = "exploratory"
                        prob = exact_prob(z[kp][k], z[km][k])
                        c = W.pixel_counts(prob, gt.astype(np.float32), skin)
                        rows.append(dict(base, model=lab, prompt=p, mode=mode, variant=v, role=role, n_seeds=1, **c, **W.pixel_metrics(c)))
    P = pd.DataFrame(rows)
    if len(P):
        P["area"] = area2score(P.pred_frac.values.astype(float).copy())
        P["area_gt"] = area2score(P.gt_frac.values.astype(float).copy())
    return P


def wb_summary(P):
    out = []
    for key, g in P.groupby(["model", "prompt", "mode", "variant", "role"], sort=False):
        tot = {k: g[k].sum() for k in ("tp", "fp", "fn", "tn", "soft_inter", "soft_p", "soft_g")}
        r = dict(zip(["model", "prompt", "mode", "variant", "role"], key), n_photos=len(g))
        r.update({f"{k}_micro": v for k, v in W.pixel_metrics(tot).items()})
        r.update({f"{k}_macro": g[k].mean() for k in ("dice", "precision", "recall", "fp_fraction", "soft_dice")})
        r.update(gt_frac=g.gt_frac.mean(), pred_frac=g.pred_frac.mean(), frac_MAE=(g.pred_frac - g.gt_frac).abs().mean(),
                 area_MAE=(g.area - g.area_gt).abs().mean(), area_bias=(g.area - g.area_gt).mean(),
                 fpf_no_lesion_photos=g.loc[g.gt_frac == 0, "fp_fraction"].mean() if (g.gt_frac == 0).any() else np.nan,
                 n_no_lesion=int((g.gt_frac == 0).sum()))
        out.append(r)
    return pd.DataFrame(out)


# -------------------------------------------------------------------------------------------------------------- main
def md(df, nd=3):
    return df.round(nd).to_markdown(index=False) if len(df) else "_(no rows)_"


def main():
    global ANALYSIS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "runs" / "results" / "foundation_seg"))
    ap.add_argument("--analysis-root", default=str(ANALYSIS),
                    help="folder with the inputs written by other scripts (qualitative/private_id_map.csv, "
                         "foundation_seg/PREREGISTRATION.md) and the default parent of --out")
    ap.add_argument("--out", default=None, help="default: <analysis-root>/foundation_seg")
    ap.add_argument("--models", nargs="+", default=list(FOUNDATION))
    args = ap.parse_args()
    ANALYSIS = Path(args.analysis_root)
    out = Path(args.out) if args.out else ANALYSIS / "foundation_seg"
    out.mkdir(parents=True, exist_ok=True)
    prereg = ANALYSIS / "foundation_seg" / "PREREGISTRATION.md"
    models = [m for m in args.models if (Path(args.results) / m).exists()]

    P = roi_eval(args.results, models)
    S = roi_summary(P) if len(P) else pd.DataFrame()
    C = roi_convention(P) if len(P) else pd.DataFrame()
    T = roi_paired(P) if len(P) else pd.DataFrame()
    PW = wb_eval(args.results, models)
    SW = wb_summary(PW) if len(PW) else pd.DataFrame()
    for name, df in (("roi_per_image", P.drop(columns=[c for c in P.columns if c.startswith("_")]) if len(P) else P),
                     ("roi_summary", S), ("roi_convention", C), ("roi_paired", T), ("wb_per_photo", PW), ("wb_summary", SW)):
        df.to_csv(out / f"{name}.csv", index=False)

    meta = {m: [json.load(open(f)) for f in sorted(glob.glob(str(Path(args.results) / m / "*" / "meta.json")))] for m in models}
    L = [prereg.read_text(encoding="utf-8") if prereg.exists() else "(PREREGISTRATION.md missing)", "\n---\n# Results\n",
         "Generated by `analysis/foundation_seg_eval.py`. Inference: `baselines/foundation_seg.py` "
         "(see `baselines/README.md`). The figures named in the pre-registration are not rendered by this script.\n",
         "## Runs\n", md(pd.DataFrame([dict(model=m, dataset=x["dataset"], n=x.get("n_written"), device=x["device"], dtype=x["dtype"],
                                             s_per_item=x.get("seconds_per_item"), peak_gpu_gb=x.get("peak_gpu_gb"), prompts=", ".join(x["prompts"]))
                                        for m, v in meta.items() for x in v]), 2), ""]
    if len(S):
        cols = ["dataset", "model", "prompt", "variant", "role", "n", "dice_union", "dice_union_micro", "iou_union", "dice_m1", "dice_m2",
                "dice_inter", "area_MAE", "area_bias", "native_area_MAE", "frac_MAE", "pred_frac", "gt_frac", "empty_pred"]
        prim = S[S.role.isin(["primary", "comparator (primary)"])]
        L += ["## ROI: lesion segmentation and area score (primary prompts and comparators)\n",
              "Dice / IoU = mean over images (macro); `_micro` = pooled pixels. Area score = `utils.area2score` (continuous) of the "
              "predicted lesion fraction; GT = mean of the 2 raters' area scores. `native_area_MAE` = the comparator's own area output "
              "(mean over MC samples). Human reference: mean M1-vs-M2 Dice = `rater_dice`.\n",
              md(prim[[c for c in cols + ["rater_dice"] if c in prim]]), "",
              "### All prompts and variants (sensitivity / exploratory)\n", md(S[[c for c in cols if c in S]]), "",
              "### Oracle prompt (optimistic upper bound; selected on test data, NOT a primary result)\n",
              md(S[S.variant == "default"].loc[lambda d: d.model.isin([v[0] for v in FOUNDATION.values()])]
                 .sort_values("dice_union", ascending=False).groupby(["dataset", "model"]).head(1)[cols[:8] + ["area_MAE"]]), ""]
    if len(C):
        L += ["## ROI annotation-convention analysis\n", md(C), ""]
    if len(T):
        L += ["## ROI paired comparison: primary foundation model − comparator\n",
              f"Per-image differences; 95% percentile bootstrap CI ({N_BOOT} resamples, seed {SEED}); two-sided Wilcoxon signed-rank.\n", md(T), ""]
    if len(SW):
        cols = ["model", "prompt", "mode", "variant", "role", "n_photos", "dice_micro", "dice_macro", "precision_micro", "recall_micro",
                "fp_fraction_micro", "fp_fraction_macro", "soft_dice_micro", "gt_frac", "pred_frac", "frac_MAE", "area_MAE", "fpf_no_lesion_photos"]
        L += ["## Whole body: 20_ext_whole holdout (82 SNUBH photos), inside the skin mask\n",
              "wb_eval.pixel_counts / pixel_metrics (prediction = probability ≥ 0.5). FPF = FP / non-lesional skin. Photos are clustered "
              "within 4 patients (descriptive). A comparator with n_photos < 82 had incomplete maps when this ran (re-run after its job).\n",
              md(SW[SW.role.isin(["primary", "comparator", "secondary (other mode)", "secondary"])][cols]), "",
              "### All prompts / modes / variants\n", md(SW[cols]), ""]
    L += ["## Files\n", "`roi_per_image.csv`, `roi_summary.csv`, `roi_convention.csv`, `roi_paired.csv`, `wb_per_photo.csv` (anonymised IDs), "
          "`wb_summary.csv`.\n"]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[foundation_seg_eval] ROI rows {len(P)}, WB rows {len(PW)} -> {out}/REPORT.md")


if __name__ == "__main__":
    main()
