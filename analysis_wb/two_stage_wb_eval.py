#!/usr/bin/env python
"""Whole-body evaluation of the two-stage baseline vs the HPU-Nets. CPU only.

    python analysis_wb/two_stage_wb_eval.py        # -> runs/analysis/two_stage_wb/{REPORT.md, REPORT_WB.md, *.csv}

Runs analysis_wb/wb_eval.py's own main() (imported read-only: identical expert loading, temp3.py regional / patient
aggregation, ICC(2,1) / MAE / Bland-Altman / Spearman / Leshem-band kappa, pixel Dice/FPF on 20_ext_whole holdout +
selected, per seed, seed_mean and seed ensemble) on the model list below, then writes a compact REPORT.md with the
primary comparisons (patient total vs mean(E1, E2), photo-level components, pixel level).
Two-stage result dirs come from baselines/two_stage_wb.py with the revised colour pipeline (--color-fix;
runs/results/two_stage_color_wb/wbseg_resnet50_soft_<agg>/seed*/, WB-adapted stage 1 trained 100 epochs,
runs/baselines/two_stage_color_wb/seg_wb; stage-1 maps runs/results/two_stage_color_wb/wbseg/seed*/). Proposed HPU-Net =
the corrected WB fine-tune (wb_hpunet_fixed_b1e-1_w1a_masks_teacher). Every multi-seed row uses seeds 0-2 (K = 3).
"ensemble" over seeds = photo values averaged over seeds = the mean of the pooled T x seeds samples (pooled two-stage,
as the ROI tables).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import analysis_wb.wb_eval as W  # noqa: E402  (read-only import; chdirs to the repo root)

TSC = "runs/results/two_stage_color_wb"  # two-stage with the revised colour pipeline (baselines/two_stage_wb.py --color-fix)
SIGNS = W.SIGNS
PROPOSED = "HPU-Net corrected WB (proposed), rule b"


def model_specs():
    """(name, run glob, suffix). Every multi-seed row pools seeds 0-2 (K = 3); final-epoch weights."""
    m = [("HPU-Net paper WB (0.0_whole v0), rule b", "runs/results/wb_paper_ref/0.0_whole_v0", "_last"),
         (PROPOSED, "runs/results/wb_hpunet_fixed_b1e-1_w1a_masks_teacher/seed[012]", "_last")]
    for agg, an in (("lw", "lesion-weighted"), ("uw", "unweighted")):
        m.append((f"Two-stage WB-seg + soft ResNet-50, {an}", f"{TSC}/wbseg_resnet50_soft_{agg}/seed[012]", "_last"))
    m.append(("Two-stage WB-seg stage 1 (pixel maps)", f"{TSC}/wbseg/seed[012]", "_last"))
    return m


def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else f"{x:.{nd}f}"


def pick_runs(g):
    """Rows to show per model: ensemble (pooled seeds) and seed_mean if multi-seed, else the single run."""
    runs = list(dict.fromkeys(g["run"]))
    if "ensemble" in runs:
        return [r for r in ("ensemble", "seed_mean") if r in runs]
    return [r for r in runs if r not in ("seed_mean",)][:1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/analysis/two_stage_wb")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    argv = [sys.argv[0], "--no-defaults", "--out", args.out]
    for name, rglob, suf in model_specs():
        argv += ["--model", f"{name}={rglob}:{suf}"]
    sys.argv = argv
    W.main()  # -> REPORT_WB.md, wb_agreement.csv, wb_pixel_summary.csv, ...

    A = pd.read_csv(f"{args.out}/wb_agreement.csv")
    ps = f"{args.out}/wb_pixel_summary.csv"
    PS = pd.read_csv(ps) if os.path.isfile(ps) else pd.DataFrame()
    L = ["# Two-stage baseline on whole-body photos vs HPU-Net (analysis_wb/two_stage_wb_eval.py)", "",
         "Question: does the joint pixel-level model help on large heterogeneous WB photos? The two-stage baseline "
         "(DeepLabV3-R50 lesion segmentation + ROI-trained image-level classifier, soft labels) is run through the same "
         "WB tiling as the HPU-Net (baselines/two_stage_wb.py: body mask, crop, x256/384, 256-px tiles stride 96, 8 "
         "orientations, cosine blending), with the revised colour pipeline (colour constancy at training and test, as the "
         "HPU-Net). Severity per sign = "
         "tile distributions aggregated by predicted lesion area (lw, primary; = mean over lesion pixels of the "
         "blended per-pixel distribution) or unweighted over lesion-containing tiles (uw); 32 soft samples; "
         "EASI = area score x sum of severities. WB-seg = stage 1 fine-tuned on the whole-body training data of the "
         "proposed model (baselines/two_stage_wb_seg_train.py, seeds 0-2, 100 epochs); the classifier is "
         "ROI-trained. Proposed = corrected HPU-Net WB fine-tune. "
         "Same aggregation and metrics as analysis_wb/wb_eval.py (full tables: REPORT_WB.md). Final-epoch weights for "
         "every model. **Primary reference = mean(E1, E2)**; ensemble = pooled seeds.", ""]
    ai = A[~A["model"].str.startswith("expert")]
    sel = ai[(ai.level == "patient") & (ai.reference == "E12") & (ai.cohort == "all")]
    L += ["## Patient total vs mean(E1, E2), all 14 patients (PRIMARY)", "",
          "| Model | Run | ICC(2,1) [95% CI] | MAE | Bias | Spearman ρ | κ quad | mean AI / ref |", "|---|---|---|---|---|---|---|---|"]
    for m, g in sel.groupby("model", sort=False):
        for r in pick_runs(g):
            x = g[g.run == r].iloc[0]
            sd = f" ± {fmt(x['ICC2_1_sd'])}" if r == "seed_mean" and "ICC2_1_sd" in x and pd.notna(x.get("ICC2_1_sd")) else ""
            L.append(f"| {m} | {r} | {fmt(x.get('ICC2_1'))}{sd} [{fmt(x.get('ICC_lo'))}, {fmt(x.get('ICC_hi'))}] | {fmt(x['MAE'])} | "
                     f"{fmt(x['bias'])} | {fmt(x.get('spearman_rho'))} | {fmt(x.get('kappa_quad'))} | {fmt(x['mean_ai'])} / {fmt(x['mean_ref'])} |")
    L.append("")
    comp = ai[(ai.level == "component") & (ai.reference == "E12")]
    if len(comp):
        L += ["## Photo-level components vs mean(E1, E2) (n = 140): MAE (ICC) [mean AI / mean ref]", "",
              "| Model | Run | Area score | " + " | ".join(SIGNS) + " |", "|---|---|---|---|---|---|---|"]
        for m, g in comp.groupby("model", sort=False):
            for r in pick_runs(g):
                gg = g[g.run == r].set_index("region")
                L.append(f"| {m} | {r} | " + " | ".join(
                    f"{fmt(gg.loc[c, 'MAE'])} ({fmt(gg.loc[c, 'ICC2_1'])}) [{fmt(gg.loc[c, 'mean_ai'])}/{fmt(gg.loc[c, 'mean_ref'])}]"
                    for c in ["Area"] + SIGNS) + " |")
        L.append("")
    if len(PS):
        L += ["## Pixel-level lesion segmentation, SNUBH whole photos (site = all)", "",
              "| Model | Run | Split | Photos | Dice micro | Dice macro | Precision | Recall | FPF | GT frac | Pred frac |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for (m, sp), g in PS[PS.site == "all"].groupby(["model", "split"], sort=False):
            for r in pick_runs(g):
                x = g[g.run == r].iloc[0]
                L.append(f"| {m} | {r} | {sp} | {x['n_photos']:.0f} | {fmt(x['dice_micro'])} | {fmt(x['dice_macro'])} | "
                         f"{fmt(x['precision_micro'])} | {fmt(x['recall_micro'])} | {fmt(x['fp_fraction_micro'], 3)} | "
                         f"{fmt(x['gt_frac_mean'])} | {fmt(x['pred_frac_mean'])} |")
        L.append("")
    L += ["## Notes", "",
          "- HPU-Net rows reuse the existing WB test outputs (scripts_rev/wb_test.sh); every multi-seed row = seeds 0-2.",
          "- E3 is not independent for the SNUBH-trained models (proposed; WB-seg stage 1 uses SNUBH masks but no E3 grades).",
          "- Patient n = 14 (ext n = 4 descriptive only); photos are clustered within patients.", ""]
    with open(f"{args.out}/REPORT.md", "w") as f:
        f.write("\n".join(L))
    print(f"[two_stage_wb_eval] -> {args.out}/REPORT.md")


if __name__ == "__main__":
    main()
