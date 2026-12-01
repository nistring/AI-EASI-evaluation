"""Fig. 4 of the revised manuscript: pairwise ICC(2,1) matrices of dermatologists 1-3 (E1-E3) and the proposed whole-body
model (corrected HPU-Net WB fine-tune wb_hpunet_fixed_b1e-1_w1a_masks_teacher, 3-seed ensemble, final epoch, rule b) for the
four regional scores (unweighted: head & neck, trunk, upper limbs, lower limbs) and the patient-level EASI, n = 14 patients.
Same layout and colour scale as the submitted Fig. 3 (2 x 2 regional panels + a larger EASI panel; seaborn 'rocket',
0-1). The submitted figure's values are ICC(2,1) (they equal the pairwise ICC(2,1) of analysis_wb/wb_eval.py for the
expert pairs and the submitted model), although its caption said ICC(2,k).

The ICCs are recomputed here with wb_eval.agreement (pingouin ICC2) from the expert sheets (wb_eval.load_experts /
aggregate) and the model's patient values (runs/analysis/wb/wb_patient_values.csv), and every value is asserted to equal the
corresponding row of runs/analysis/wb/wb_agreement.csv. CPU only.

Usage (repo root): python analysis/wb_icc_matrix.py --out runs/analysis/revision_figs
Outputs: Fig4_WB_icc_matrix.{png,svg,pdf} and Fig4_WB_icc_matrix.csv (long format: region, rater_a, rater_b, ICC, CI).
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis_wb"))
import wb_eval as W  # noqa: E402  (read-only import; chdirs to the repo root)

MODEL = "wb_hpunet_fixed_b1e-1_w1a_masks_teacher_last"
RUN = "ensemble"
RATERS = ["E1", "E2", "E3", "M"]
TICKS = ["1", "2", "3", "Model"]  # 1-3 = dermatologists 1-3 (as the submitted figure: 1, 2, 3, AI)
PANELS = [("HN", "(a) Head and neck"), ("Trunk", "(b) Trunk"), ("Arm", "(c) Upper limbs"), ("Leg", "(d) Lower limbs")]


def stored(A, a, b, reg):
    """the wb_agreement.csv value for the pair (model rows: model vs reference Ek; expert rows: 'expert Ea vs Eb')."""
    lev = "patient" if reg == "Total" else "region"
    sel = A[(A.cohort == "all") & (A.level == lev) & (A.region == reg)]
    if "M" in (a, b):
        e = a if b == "M" else b
        sel = sel[(sel.model == MODEL) & (sel.run == RUN) & (sel.reference == e)]
    else:
        sel = sel[(sel.model == f"expert {a} vs {b}") & (sel.reference == b)]
    assert len(sel) == 1, (a, b, reg, len(sel))
    return float(sel.ICC2_1.iloc[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/analysis/revision_figs")
    ap.add_argument("--wb", default="runs/analysis/wb")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    photo, _ = W.load_experts()
    vals = {e: W.aggregate(photo, f"{e}_EASI") for e in ["E1", "E2", "E3"]}
    pv = pd.read_csv(Path(args.wb) / "wb_patient_values.csv")
    pv = pv[(pv.model == MODEL) & (pv.run.astype(str) == RUN)].set_index("ID")
    if pv.empty:
        raise SystemExit(f"no patient values for {MODEL} / {RUN}")
    vals["M"] = pv[W.REGIONS].reindex(vals["E1"].index)
    assert vals["M"].notna().all().all() and len(vals["M"]) == 14
    A = pd.read_csv(Path(args.wb) / "wb_agreement.csv")
    rows, mats = [], {}
    for reg in W.REGIONS:
        m = np.eye(len(RATERS))
        for (i, a), (j, b) in itertools.combinations(enumerate(RATERS), 2):
            # argument order as in wb_eval: agreement(model, Ek) and agreement(Ea, Eb)
            x, y = (vals["M"], vals[a]) if b == "M" else (vals[a], vals[b])
            r = W.agreement(x[reg], y[reg])
            ref = stored(A, a, b, reg)
            assert abs(r["ICC2_1"] - ref) < 1e-9, f"ICC mismatch {reg} {a}-{b}: {r['ICC2_1']} vs wb_agreement.csv {ref}"
            m[i, j] = m[j, i] = r["ICC2_1"]
            rows.append(dict(region=reg, rater_a=a, rater_b=b, n=r["n"], ICC2_1=r["ICC2_1"], ICC_lo=r["ICC_lo"], ICC_hi=r["ICC_hi"]))
        mats[reg] = m
    pd.DataFrame(rows).to_csv(out / "Fig4_WB_icc_matrix.csv", index=False)

    cmap = sns.color_palette("rocket", as_cmap=True)
    fig = plt.figure(figsize=(9.0, 4.5))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.1, 2.0, 0.07], wspace=0.45, hspace=0.35)
    kw = dict(vmin=0, vmax=1, cmap=cmap, annot=True, fmt=".2f", square=True, cbar=False, xticklabels=TICKS, yticklabels=TICKS)
    for k, (reg, title) in enumerate(PANELS):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        sns.heatmap(mats[reg], ax=ax, annot_kws=dict(fontsize=6.5), **kw)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.tick_params(labelsize=6.5, length=2)
        ax.set_yticklabels(TICKS, rotation=0)
        ax.set_xticklabels(TICKS, rotation=0)
    ax = fig.add_subplot(gs[:, 3])
    cax = fig.add_subplot(gs[:, 4])
    sns.heatmap(mats["Total"], ax=ax, annot_kws=dict(fontsize=10), **{**kw, "cbar": True}, cbar_ax=cax)
    ax.set_title("(e) ICC matrix of the EASI", fontsize=10, loc="left")
    ax.tick_params(labelsize=9, length=3)
    ax.set_yticklabels(TICKS, rotation=0)
    ax.set_xticklabels(TICKS, rotation=0)
    cax.set_yticks([0, 1])
    cax.tick_params(labelsize=9)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"Fig4_WB_icc_matrix.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    R = pd.DataFrame(rows)
    print(R.assign(pair=R.rater_a + "-" + R.rater_b).pivot(index="pair", columns="region", values="ICC2_1")[W.REGIONS].round(2).to_string())


if __name__ == "__main__":
    main()
