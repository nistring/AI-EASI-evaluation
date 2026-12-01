"""Why the whole-body model under-scores: area score vs severity, and rank agreement (Discussion of the revision). CPU only.

Proposed whole-body model (3 seeds averaged, final epoch, rule b) and the submitted model (re-tested, rule b) against the mean
of the three dermatologists, on the 140 photographs of the 14 patients:
  - mean area score, severity sum and image-level score of the model and of the dermatologists, per sign as well;
  - photographs with lesions for the dermatologists but none for the model, and the reverse;
  - patient-level EASI with the dermatologists' area score or severity swapped in (counterfactuals);
  - Spearman correlation and mean of the patient-level EASI for every pair of dermatologists and the proposed model.

Output: printed and written to runs/analysis/wb/underscoring.txt.
Usage (repo root): python analysis_wb/wb_underscoring.py [--out runs/analysis/wb]
"""
import argparse
import glob
import itertools
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_eval as W  # noqa: E402  (chdirs to the repo root)

SIGNS = W.SIGNS
MODELS = [("proposed", "runs/results/wb_hpunet_fixed_b1e-1_w1a_masks_teacher/seed[0-9]*"),
          ("submitted (re-test, rule b)", "runs/results/wb_paper_ref/0.0_whole_v0")]
L = []


def say(s=""):
    print(s)
    L.append(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/analysis/wb")
    args = ap.parse_args()
    exp, _ = W.load_experts()
    for s in ["Area"] + SIGNS:
        exp[f"R_{s}"] = (exp[f"E1_{s}"] + exp[f"E2_{s}"] + exp[f"E3_{s}"]) / 3
    exp["R_sev"] = exp[[f"R_{s}" for s in SIGNS]].sum(1)
    exp["R_EASI"] = (exp["E1_EASI"] + exp["E2_EASI"] + exp["E3_EASI"]) / 3

    for label, pattern in MODELS:
        runs = [W.read_run(d, "_last") for d in sorted(glob.glob(pattern))]
        ai = sum(r[["AI_EASI", "AI_Area"] + [f"AI_{s}" for s in SIGNS]] for r in runs) / len(runs)
        df = exp.join(ai, on="Photo")
        assert df.AI_EASI.notna().all(), df.AI_EASI.isna().sum()
        df["AI_sev"] = df[[f"AI_{s}" for s in SIGNS]].sum(1)
        say(f"\n=== {label}: {len(runs)} run(s), {len(df)} photos")
        for a, r, name in [("AI_Area", "R_Area", "area score (0-6)"), ("AI_sev", "R_sev", "severity sum (0-12)"),
                           ("AI_EASI", "R_EASI", "image-level score")]:
            d = df[a] - df[r]
            say(f"{name:22s} model {df[a].mean():5.2f}  derm {df[r].mean():5.2f}  diff {d.mean():+5.2f}  "
                f"ratio {df[a].mean() / df[r].mean():.2f}  rho {stats.spearmanr(df[a], df[r])[0]:.2f}")
        for s in SIGNS:
            say(f"   {s:20s} model {df['AI_' + s].mean():.2f}  derm {df['R_' + s].mean():.2f}")
        say(f"photos derm area>0 & model area<0.5: {int(((df.R_Area > 0) & (df.AI_Area < 0.5)).sum())} | "
            f"derm area==0 & model area>=1: {int(((df.R_Area == 0) & (df.AI_Area >= 1)).sum())}")

        def total(col_area, col_sev):  # patient level (EASI weights) of area score x severity sum
            df["_x"] = df[col_area] * df[col_sev]
            return W.aggregate(df, "_x")["Total"]

        ref = W.aggregate(df, "R_EASI")["Total"]
        model = W.aggregate(df, "AI_EASI")["Total"]
        say(f"patient EASI: model {model.mean():.2f} (area x sev of means {total('AI_Area', 'AI_sev').mean():.2f}) vs derm "
            f"{ref.mean():.2f}; bias {(model - ref).mean():+.2f}")
        say(f"  with derm area score x model severity: {total('R_Area', 'AI_sev').mean():.2f}; "
            f"model area score x derm severity: {total('AI_Area', 'R_sev').mean():.2f}; "
            f"derm area x derm sev: {total('R_Area', 'R_sev').mean():.2f}")
        say(df.groupby("Weight")[["AI_Area", "R_Area", "AI_sev", "R_sev"]].mean().round(2).to_string())
        if label == "proposed":
            T = {e: W.aggregate(df, f"{e}_EASI")["Total"] for e in ("E1", "E2", "E3")}
            T["M"] = model
            say("patient-level EASI, pairs (M = proposed model):")
            for a, b in itertools.combinations(T, 2):
                say(f"  {a} {b} rho {stats.spearmanr(T[a], T[b])[0]:.2f}  mean {T[a].mean():.2f} vs {T[b].mean():.2f}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "underscoring.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
