"""Lesion-threshold and clinical-bin sensitivity of the proposed ROI model (Supplementary Table S1). CPU only.

A pixel is lesional when the sum of its 4 predicted sign grades is >= the lesion threshold (pre-specified: 2, the
paper's "> 1"). Thresholds 1 and 3 are sensitivity analyses tested on the GPU with
`main.py --phase test --set test.lesion_threshold={1,3} --set test.severity_mode=lesion_mean` on the final-epoch
checkpoints (runs/results/thr_sens/<exp>_seed<k>/<ds>_thr<t>/results.pkl); threshold 2 is the main test run
(runs/results/<exp>/seed<k>/<ds>_last/results.pkl).

Metrics are analysis/final_tables.py's own (`metrics`, imported read-only) on the 3 seeds pooled (K = 3), with the same
GT (mean of the 10 annotations), the same 2,000 image-bootstrap resamples (same seed and draw order, so threshold 2
reproduces the main row of final_tables.py including its CIs): composite MAE [95% CI], rho(SD) = Spearman of the pooled predictive SD vs the SD
of the 10 annotated totals [95% CI], coverage of the 10 annotated totals by the 2.5-97.5 % interval. Also composite
bias and area-score MAE / bias (vs the mean of the 2 rater area scores).

Rule (c) (rule (b) + severity rounded to 0.5 + clinical integer area bins, for AI and GT area alike) is derived on the CPU
from the stored rule-(b) per-sample outputs (`severity`, `area_frac`): sev_c = round(sev_b / 0.5) * 0.5, area_c =
area2score(area_frac, 'discrete'), EASI_c = area_c x sev_c (zeroed where area_c = 0, as utils.cal_EASI). This is exact:
the derivation is checked against the GPU rule-(c) re-test of the submitted model (runs/results/retest/paper/
0.0_version_*/<ds>_last_{b,c}, scripts_rev/retest.sh).

    python analysis/thr_sens_table.py [--exp screen_hpunet_fixed_pre_color_b1e-1] [--out runs/analysis/thr_sens]

Outputs: thr_sens.csv, rule_c.csv, REPORT.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))
import final_tables as FT  # noqa: E402  (read-only import)
from common import DATASETS, load_roi  # noqa: E402
from utils import area2score  # noqa: E402

THRESHOLDS = (1, 2, 3)


def paths(exp, ds, thr):
    R = REPO / "runs" / "results"
    if thr == 2:
        p = [R / exp / f"seed{s}" / f"{ds}_last" / "results.pkl" for s in range(3)]
    else:
        p = [R / "thr_sens" / f"{exp}_seed{s}" / f"{ds}_thr{thr}" / "results.pkl" for s in range(3)]
    missing = [str(x) for x in p if not x.exists()]
    if missing:
        raise SystemExit(f"missing inputs (K = 3 seeds required): {missing}")
    return p


def rule_c_run(run, frac, gfrac):
    """Rule-(b) run (load_run dict) + its area fractions -> rule-(c) run (AI and GT), see the module docstring."""
    a = area2score(frac.copy(), "discrete")
    sev = np.round(run["severity"] / 0.5) * 0.5 * (a[..., None] > 0)
    ga = area2score(gfrac.copy(), "discrete")  # B, 2 (mask raters)
    B = len(ga)
    gsev = run["gt_sev"]  # B, 5, 4
    gt_easi = (ga[:, :, None, None] * gsev[:, None]).reshape(B, -1, 4)  # B, 10, 4 (mask rater major, as main.py)
    return dict(run, area=a, severity=sev, easi=a[..., None] * sev, gt_area=ga, gt_easi=gt_easi)


def load_with_frac(p, G):
    run = FT.load_run(str(p), G)
    r = pd.read_pickle(p)
    names = [n.split(".")[0] for n in FT.file_names(str(p), r)]
    pos = {n: i for i, n in enumerate(names)}
    idx = np.array([pos[n.split(".")[0]] for n in G["names"]])
    frac = np.asarray(r["area_frac"], np.float64)[idx]
    gfrac = np.asarray(r["gt_area_frac"], np.float64)[idx]
    assert np.allclose(area2score(gfrac.copy(), "continuous"), G["gt_area"], atol=1e-4), f"{p}: GT area fraction mismatch"
    return dict(run, gt_sev=G["gt_sev"]), frac, gfrac


def summary(runs, G, idx):
    Mx = FT.stack(runs, "pool")
    Ge = FT.g_eff(G, runs)
    m = FT.metrics(Mx, Ge, idx, "pooled", [x["ged"] for x in runs])
    x, y = Mx["easi"].sum(-1)[0].mean(-1), Ge["gt_easi"].sum(-1).mean(1)
    a, ga = Mx["area"][0].mean(-1), Ge["gt_area"].mean(1)
    return dict(n_images=len(y), K=len(runs), samples=Mx["easi"].shape[2], composite_MAE=m["Total"],
                composite_MAE_ci_lo=m["Total_ci_lo"], composite_MAE_ci_hi=m["Total_ci_hi"], composite_bias=(x - y).mean(),
                area_MAE=np.abs(a - ga).mean(), area_bias=(a - ga).mean(), rho=m["rho"], rho_ci_lo=m["rho_ci_lo"],
                rho_ci_hi=m["rho_ci_hi"], coverage=m["coverage"], coverage_ci_lo=m["coverage_ci_lo"],
                coverage_ci_hi=m["coverage_ci_hi"])


def check_rule_c_derivation(G_all):
    """CPU rule (c) from rule-(b) outputs vs the GPU rule-(c) re-test (submitted model, 5 runs): max abs differences."""
    out = []
    for ds in DATASETS:
        G = G_all[ds]
        for s in range(5):
            base = REPO / "runs" / "results" / "retest" / "paper" / f"0.0_version_{s}"
            pb, pc = base / f"{ds}_last_b" / "results.pkl", base / f"{ds}_last_c" / "results.pkl"
            if not (pb.exists() and pc.exists()):
                continue
            rb, frac, gfrac = load_with_frac(pb, G)
            derived = rule_c_run(rb, frac, gfrac)
            gpu = FT.load_run(str(pc), G, allow_gt_area=True)
            out.append(dict(dataset=ds, run=s, **{f"maxdiff_{k}": float(np.abs(derived[k] - gpu[k]).max())
                                                    for k in ("area", "severity", "easi", "gt_area", "gt_easi")}))
    return pd.DataFrame(out)


def f2(x, d=2):
    return f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="screen_hpunet_fixed_pre_color_b1e-1", help="proposed ROI model (runs/results/<exp>)")
    ap.add_argument("--out", default=str(REPO / "runs" / "analysis" / "thr_sens"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, _ = load_roi(REPO)
    G_all = {ds: data[("GT", ds)] for ds in DATASETS}
    rng = np.random.default_rng(FT.SEED)  # same resamples as final_tables.build_rows (drawn per dataset in this order)
    rows, rc = [], []
    for ds in DATASETS:
        G = G_all[ds]
        idx = rng.integers(0, len(G["names"]), (FT.N_BOOT, len(G["names"])))
        for thr in THRESHOLDS:
            loaded = [load_with_frac(p, G) for p in paths(args.exp, ds, thr)]
            runs = [r for r, _, _ in loaded]
            rows.append(dict(dataset=DATASETS[ds], threshold=thr, main=thr == 2, **summary(runs, G, idx)))
            if thr == 2:
                rc.append(dict(dataset=DATASETS[ds], rule="rule (b)", **summary(runs, G, idx)))
                rc.append(dict(dataset=DATASETS[ds], rule="rule (c), derived", **summary([rule_c_run(*x) for x in loaded], G, idx)))
    T, C = pd.DataFrame(rows), pd.DataFrame(rc)
    chk = check_rule_c_derivation(G_all)
    T.to_csv(out / "thr_sens.csv", index=False)
    C.to_csv(out / "rule_c.csv", index=False)
    chk.to_csv(out / "rule_c_derivation_check.csv", index=False)

    L = [f"# Lesion-threshold sensitivity and rule (c): proposed ROI model (`{args.exp}`, 3 seeds pooled, final epoch)", "",
         __doc__.split("\n\n    python")[0], "",
         "## Lesion threshold (rule b)", "",
         "| Test set | Threshold | Composite MAE [95% CI] | Composite bias | Area-score MAE | Area-score bias | ρ(SD) [95% CI] | Coverage |",
         "|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        thr = f"**≥{r.threshold} (main)**" if r.main else f"≥{r.threshold}"
        L.append(f"| {r.dataset} | {thr} | {f2(r.composite_MAE)} [{f2(r.composite_MAE_ci_lo)}, {f2(r.composite_MAE_ci_hi)}] | "
                 f"{r.composite_bias:+.2f} | {f2(r.area_MAE)} | {r.area_bias:+.2f} | {f2(r.rho)} [{f2(r.rho_ci_lo)}, {f2(r.rho_ci_hi)}] | "
                 f"{f2(r.coverage)} |")
    L += ["", "## Severity rule (c) vs rule (b) (threshold 2)", "",
          "| Test set | Rule | Composite MAE [95% CI] | Composite bias | Area-score MAE | ρ(SD) [95% CI] | Coverage |", "|---|---|---|---|---|---|---|"]
    for r in C.itertuples():
        L.append(f"| {r.dataset} | {r.rule} | {f2(r.composite_MAE)} [{f2(r.composite_MAE_ci_lo)}, {f2(r.composite_MAE_ci_hi)}] | "
                 f"{r.composite_bias:+.2f} | {f2(r.area_MAE)} | {f2(r.rho)} [{f2(r.rho_ci_lo)}, {f2(r.rho_ci_hi)}] | {f2(r.coverage)} |")
    L += ["", "Rule-(c) area scores (AI and GT) are clinical integer bins, so the area-score MAE of rule (c) is on the binned scale.", "",
          "## Check of the CPU rule-(c) derivation against the GPU rule-(c) re-test (submitted model, max |difference|)", "",
          chk.to_markdown(index=False) if len(chk) else "_(GPU rule-(c) reference runs not found)_", ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
