"""ROI results of the revision (Tables 2 and 3, Supplementary Tables S2 and S4): one row per model and test set.

Reporting rule:
  - final-epoch weights (`last.ckpt` / `last.pt`) for every model;
  - severity rule (b), test.severity_mode = lesion_mean;
  - probabilistic models: all samples of the 3 independently trained seeds pooled (kind = pooled), plus the mean ± SD of
    the single runs (kind = single); deterministic models: the seeds as members of a deep ensemble (kind = ensemble);
  - MAE against the mean of the 10 annotations; rho = Spearman correlation between the predictive SD and the SD of the
    10 annotated scores; coverage of the annotated scores by the 2.5-97.5 % predictive interval; energy distance;
    pixel GED; 95 % CIs from 2,000 image-bootstrap resamples (drawn once per test set and shared by all models).

Models (`specs()`; run folders keep the names under which they were trained, see configs/README.md):
  - proposed model and its ablations: runs/results/{screen_hpunet_fixed_pre_color_b1e-1, hpunet_fixed_b1e-1_softmax,
    ordunet_fixed_b1e-1}/seed*/<ds>_last/results.pkl;
  - two-stage pipelines with one segmenter per rater (scripts_rev/two_stage_seed.sh, two_stage_maps.py --seg-raters):
    runs/maps/two_stage_rater_{resnet50_soft,vit_s16_soft}_last/<ds>/results_pooled.pkl;
  - vision-language models: runs/vlm/<model>_<zero|few>_<ds>/results.pkl (10 sampled answers per image);
  - the submitted model re-tested with rule (b): runs/results/retest/paper/0.0_version_*/<ds>_last_b/results.pkl;
  - pooled pixel GED: runs/maps/<name>/<ds>/ged.csv from scripts_rev/save_maps.py / two_stage_maps.py.
Seeds are found with globs; a model without results becomes a "missing" row.

Outputs (<out>): rows_final.csv, supp_per_component_rho.csv (rho per area score / severity / sign term), TABLES_FINAL.md.

Usage (from the repo root):
  python analysis/final_tables.py --out runs/analysis/final
"""

import argparse
import glob
import json
import pickle
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, SIGNS, energy_distance, load_roi, spearman_last, summarise  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 20261114
N_BOOT = 2000
TEX_SIGNS = ["Erythema", "Induration", "Excoriation", "Lichenification"]
VLM_MODELS = [("Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B"), ("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B"), ("medgemma-4b-it", "MedGemma-4B")]


def seed_of(path):
    m = re.search(r"(seed|version_)(\d+)", path)
    return int(m.group(2)) if m else -1


# name, group, kind ('prob' | 'det' | 'vlm'), results pattern (final epoch), maps dir (pooled pixel GED), note
def specs():
    S = []
    F = "runs/results/{exp}/seed*/{{ds}}_last/results.pkl"
    for exp, name, kind in [("screen_hpunet_fixed_pre_color_b1e-1", "Revised ordinal HPU-Net", "prob"),  # proposed
                            ("hpunet_fixed_b1e-1_softmax", "Softmax ablation (corrected recipe)", "prob"),
                            ("ordunet_fixed_b1e-1", "Deterministic ordinal U-Net (corrected recipe)", "det")]:
        S.append(dict(name=name, group="Proposed model and ablations", kind=kind, last=F.format(exp=exp),
                      maps=f"runs/maps/{exp}/{{ds}}", note=""))
    for v, name in [("resnet50_soft", "Two-stage ResNet-50, soft labels, per-rater segmenters"),
                    ("vit_s16_soft", "Two-stage ViT-S/16, soft labels, per-rater segmenters")]:
        d = f"runs/maps/two_stage_rater_{v}_last/{{ds}}"  # pooled results and ged.csv of scripts_rev/two_stage_maps.py
        S.append(dict(name=name, group="Two-stage pipelines", kind="prob", last=d + "/results_pooled.pkl", maps=d,
                      note="one segmenter per rater mask"))
    for m, short in VLM_MODELS:
        for mode in ["zero", "few"]:
            S.append(dict(name=f"{short} ({mode}-shot)", group="Vision-language models", kind="vlm",
                          last=f"runs/vlm/{m}_{mode}_{{ds}}/results.pkl", maps=None, note="10 sampled answers"))
    S.append(dict(name="v9 ordinal HPU-Net", group="Submitted model, re-tested (rule b, final epoch)", kind="prob",
                  last="runs/results/retest/paper/0.0_version_*/{ds}_last_b/results.pkl", maps="runs/maps/paper_0.0/{ds}", note=""))
    return S


def source(sp):
    """(results pattern, maps dir, note) of a model."""
    return sp["last"], sp["maps"], sp["note"]


def file_names(pkl, r):
    if "file_names" in r:
        return list(r["file_names"])
    p = Path(pkl).parent
    if (p / "file_names.json").exists():
        return json.load(open(p / "file_names.json"))
    return pd.read_csv(p / "easi.csv", index_col=0).index.tolist()


class NaNInResults(ValueError):
    """A results.pkl with NaN predictions: never silently replaced or skipped."""


def load_run(pkl, G, allow_gt_area=False):
    """Aligns a results.pkl to the reference image order (by file stem). allow_gt_area: rule (c) bins the GT area too."""
    with open(pkl, "rb") as fh:
        r = pickle.load(fh)
    names = [n.split(".")[0] for n in file_names(pkl, r)]
    pos = {n: i for i, n in enumerate(names)}
    ref = [n.split(".")[0] for n in G["names"]]
    missing = [n for n in ref if n not in pos]
    if missing:
        raise ValueError(f"{pkl}: {len(missing)} test images missing")
    idx = np.array([pos[n] for n in ref])
    out = {k: np.asarray(r[k], np.float64)[idx] for k in ["area", "severity", "easi"]}
    for k in ["area", "severity", "easi"]:
        if np.isnan(out[k]).any():
            raise NaNInResults(f"{pkl}: {int(np.isnan(out[k]).sum())} NaN values in {k!r}")
    out["ged"] = np.asarray(r["ged"], np.float64)[idx] if "ged" in r else np.full(len(idx), np.nan)
    assert np.array_equal(np.asarray(r["gt_severity"])[idx], G["gt_sev"]), f"{pkl}: GT severity mismatch"
    out["gt_area"] = np.asarray(r["gt_area"], np.float64)[idx]
    out["gt_easi"] = np.asarray(r["gt_easi"], np.float64)[idx]
    if not allow_gt_area:
        assert np.allclose(out["gt_area"], G["gt_area"], atol=1e-4), f"{pkl}: GT area mismatch"
    return out


def split_pooled(pkl, G):
    """results_pooled.pkl (scripts_rev/save_maps.py / two_stage_maps.py) -> one run per member (checkpoint / seed)."""
    pooled = load_run(pkl, G)
    with open(pkl, "rb") as fh:
        r = pickle.load(fh)
    ci = np.asarray(r["ckpt_index"])
    names = [str(c) for c in r.get("checkpoints", range(ci.max() + 1))]
    gcsv = Path(pkl).parent / "ged.csv"
    gdf = pd.read_csv(gcsv).assign(stem=lambda d: d.file.str.split(".").str[0]).set_index("stem") if gcsv.exists() else None
    ref = [n.split(".")[0] for n in G["names"]]
    runs, used = [], []
    for k in range(ci.max() + 1):
        sel = ci == k
        run = {key: pooled[key][:, sel] for key in ["area", "severity", "easi"]}
        run.update(gt_area=pooled["gt_area"], gt_easi=pooled["gt_easi"],
                   ged=gdf.loc[ref, f"ged_ckpt{k}"].values if gdf is not None else np.full(len(ref), np.nan))
        runs.append(run)
        used.append(f"{pkl}#{names[k]}")
    return runs, used


def collect(pattern, G, ds, allow_gt_area=False):
    if pattern is None:
        return [], []
    paths = sorted(glob.glob(pattern.format(ds=ds)), key=seed_of)
    runs, used = [], []
    for p in paths:
        try:
            if p.endswith("results_pooled.pkl"):
                rr, uu = split_pooled(p, G)
                runs += rr
                used += uu
            else:
                runs.append(load_run(p, G, allow_gt_area))
                used.append(p)
        except NaNInResults:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[final_tables] skip {p}: {e}")
    return runs, used


def g_eff(G, runs):
    """GT as scored by these runs (identical to G except under rule (c), where the GT area is binned as well)."""
    for r in runs[1:]:
        assert np.allclose(r["gt_easi"], runs[0]["gt_easi"], atol=1e-4)
    return dict(G, gt_area=runs[0]["gt_area"], gt_easi=runs[0]["gt_easi"])


def stack(runs, mode):
    """mode 'single': (V,B,T,...) per run; 'pool': (1,B,sum T,...)."""
    if mode == "single":
        T = min(r["easi"].shape[1] for r in runs)
        return {k: np.stack([r[k][:, :T] for r in runs]) for k in ["area", "severity", "easi"]}
    return {k: np.concatenate([r[k] for r in runs], 1)[None] for k in ["area", "severity", "easi"]}


def comp(Mx, c):
    if c == "Composite EASI":
        return Mx["easi"].sum(-1)
    if c == "Area score":
        return Mx["area"]
    if c.startswith("Severity"):
        return Mx["severity"][..., SIGNS.index(c[9:])]
    return Mx["easi"][..., SIGNS.index(c[10:])]


def gt_comp(G, c):
    if c == "Composite EASI":
        return G["gt_easi"].sum(-1)
    if c == "Area score":
        return G["gt_area"]
    if c.startswith("Severity"):
        return G["gt_sev"][..., SIGNS.index(c[9:])]
    return G["gt_easi"][..., SIGNS.index(c[10:])]


def metrics(Mx, G, idx, kind, ged_runs, pooled_ged=None):
    row = {}
    for c, lab in [(f"EASI term {s}", t) for s, t in zip(SIGNS, TEX_SIGNS)] + [("Composite EASI", "Total")]:
        e = np.abs(comp(Mx, c).mean(-1) - gt_comp(G, c).mean(1)[None])
        s = summarise(e.mean(1), e.mean(0)[idx].mean(1))
        row.update({lab: s["value"], f"{lab}_sd": s["sd"], f"{lab}_ci_lo": s["ci_lo"], f"{lab}_ci_hi": s["ci_hi"]})
    x, y = comp(Mx, "Composite EASI"), gt_comp(G, "Composite EASI")
    msd, rsd = x.std(-1), y.std(1)
    if msd.max() > 1e-9:
        rho = spearman_last(msd, rsd[None])
        bt = np.nanmean(spearman_last(msd[:, idx], rsd[idx][None]), 0)
        s = summarise(rho, bt)
        row.update(rho=s["value"], rho_sd=s["sd"], rho_ci_lo=s["ci_lo"], rho_ci_hi=s["ci_hi"],
                   rho_p=spearmanr(msd[0], rsd, alternative="greater")[1] if len(rho) == 1 else np.nan)
    else:
        row.update(rho=np.nan, rho_sd=np.nan, rho_ci_lo=np.nan, rho_ci_hi=np.nan, rho_p=np.nan)
    lo, hi = np.percentile(x, 2.5, axis=-1), np.percentile(x, 97.5, axis=-1)
    inside = ((y[None] >= lo[..., None] - 1e-9) & (y[None] <= hi[..., None] + 1e-9)).mean(-1)
    s = summarise(inside.mean(1), inside.mean(0)[idx].mean(1))
    row.update(coverage=s["value"], coverage_sd=s["sd"], coverage_ci_lo=s["ci_lo"], coverage_ci_hi=s["ci_hi"],
               width=(hi - lo).mean(), rater_range=np.ptp(y, 1).mean())
    ed = energy_distance(x, y)
    s = summarise(ed.mean(1), ed.mean(0)[idx].mean(1))
    row.update(energy=s["value"], energy_sd=s["sd"], energy_ci_lo=s["ci_lo"], energy_ci_hi=s["ci_hi"])
    g = np.array([r.mean() for r in ged_runs])
    if pooled_ged is not None:
        row.update(pixel_ged=pooled_ged["value"], pixel_ged_sd=np.nan, pixel_ged_ci_lo=pooled_ged["ci_lo"], pixel_ged_ci_hi=pooled_ged["ci_hi"],
                   pixel_ged_note=pooled_ged["note"])
    elif kind == "single":
        row.update(pixel_ged=np.nanmean(g) if np.isfinite(g).any() else np.nan, pixel_ged_sd=np.nanstd(g, ddof=1) if np.isfinite(g).sum() > 1 else np.nan,
                   pixel_ged_ci_lo=np.nan, pixel_ged_ci_hi=np.nan, pixel_ged_note="")
    else:
        row.update(pixel_ged=np.nan, pixel_ged_sd=np.nan, pixel_ged_ci_lo=np.nan, pixel_ged_ci_hi=np.nan,
                   pixel_ged_note=(f"pending (needs maps); mean of per-run GED = {np.nanmean(g):.3f} ± {np.nanstd(g, ddof=1):.3f}"
                                   if np.isfinite(g).sum() > 1 else "n/a"))
    return row


def pooled_ged_from_maps(maps, ds, G, idx, n_runs):
    if maps is None:
        return None
    f = Path(maps.format(ds=ds)) / "ged.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f).set_index("file")
    if not set(G["names"]) <= set(d.index):
        return None
    v = d.loc[G["names"], "ged_pooled"].values
    K = len([c for c in d.columns if c.startswith("ged_ckpt")])
    b = v[idx].mean(1)
    note = f"pooled GED from maps (K = {K})" + ("" if K == n_runs else f" — differs from the {n_runs} runs in this row")
    return dict(value=v.mean(), ci_lo=np.quantile(b, 0.025), ci_hi=np.quantile(b, 0.975), note=note)


def build_rows(G_all, specs_, rng):
    rows, per_comp = [], []
    for ds in DATASETS:
        G = G_all[ds]
        B = len(G["names"])
        idx = rng.integers(0, B, (N_BOOT, B))
        for sp in specs_:
            last_pat, maps, note = source(sp)
            runs, used = collect(last_pat, G, ds)
            base = dict(dataset=DATASETS[ds], method=sp["name"], group=sp["group"], n_runs=len(runs),
                        seeds=",".join(str(seed_of(p)) if seed_of(p) >= 0 else "1 run" for p in used), note=note, source=last_pat)
            if not runs:
                rows.append(dict(base, kind="missing", samples=0))
                continue
            variants = []
            if sp["kind"] in ("prob", "det") and len(runs) >= 2:
                variants.append(("pooled" if sp["kind"] == "prob" else "ensemble", stack(runs, "pool")))
            variants.append(("single" if sp["kind"] != "vlm" else "vlm", stack(runs, "single")))
            for kind, Mx in variants:
                pg = pooled_ged_from_maps(maps, ds, G, idx, len(runs)) if kind in ("pooled", "ensemble") else None
                r = metrics(Mx, g_eff(G, runs), idx, kind if kind != "vlm" else "single", [x["ged"] for x in runs], pg)
                rows.append(dict(base, kind=kind, samples=Mx["easi"].shape[2], **r))
                for c in ["Area score"] + [f"Severity {s}" for s in SIGNS] + [f"EASI term {s}" for s in SIGNS]:
                    xs = comp(Mx, c)
                    if xs.std(-1).max() <= 1e-9:
                        continue
                    rr = spearman_last(xs.std(-1), gt_comp(G, c).std(1)[None])
                    bt = np.nanmean(spearman_last(xs.std(-1)[:, idx], gt_comp(G, c).std(1)[idx][None]), 0)
                    s = summarise(rr, bt)
                    per_comp.append(dict(dataset=DATASETS[ds], method=sp["name"], kind=kind, component=c, rho=s["value"], rho_sd=s["sd"],
                                         ci_lo=s["ci_lo"], ci_hi=s["ci_hi"]))
    return pd.DataFrame(rows), pd.DataFrame(per_comp)


# ----------------------------------------------------------------------------------------------------
def fmt(r, key, nd=2, tex=True, scale=1.0):
    v = r.get(key, np.nan)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    v *= scale
    if r["kind"] in ("single",) and np.isfinite(r.get(f"{key}_sd", np.nan)):
        s = r[f"{key}_sd"] * scale
        return f"${v:.{nd}f}\\pm{s:.{nd}f}$" if tex else f"{v:.{nd}f} ± {s:.{nd}f}"
    lo, hi = r.get(f"{key}_ci_lo", np.nan), r.get(f"{key}_ci_hi", np.nan)
    if np.isfinite(lo):
        lo, hi = lo * scale, hi * scale
        return f"${v:.{nd}f}\\,[{lo:.{nd}f}, {hi:.{nd}f}]$" if tex else f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
    return f"${v:.{nd}f}$" if tex else f"{v:.{nd}f}"


def label(r):
    k = {"pooled": f"pooled, {r['n_runs']} seeds", "ensemble": f"{r['n_runs']}-member ensemble", "single": f"single run, n = {r['n_runs']}",
         "vlm": "10 answers", "missing": "not available"}[r["kind"]]
    return f"{r['method']} ({k})"


def ged_cell(r, tex=True):
    if r["kind"] == "missing":
        return "N/A"
    if isinstance(r.get("pixel_ged_note"), str) and r["pixel_ged_note"].startswith("pending"):
        return "pending$^\\ddagger$" if tex else r["pixel_ged_note"]
    return fmt(r, "pixel_ged", nd=3, tex=tex)


def md_rows(rows, which):
    out = []
    for _, r in rows.iterrows():
        d = {"Group": r.group, "Method": label(r), "Dataset": r.dataset}
        if r.kind == "missing":
            d["Total" if which == 2 else "ρ (SD vs rater SD)"] = "not available"
        elif which == 2:
            for c in TEX_SIGNS + ["Total"]:
                d[c] = fmt(r, c, tex=False)
        else:
            d.update({"ρ (SD vs rater SD)": fmt(r, "rho", 3, tex=False), "coverage %": fmt(r, "coverage", 1, tex=False, scale=100),
                      "width": f"{r.width:.1f}", "energy dist.": fmt(r, "energy", tex=False), "pixel GED": ged_cell(r, tex=False)})
        d["note"] = r.note if isinstance(r.note, str) else ""
        out.append(d)
    return pd.DataFrame(out).fillna("").to_markdown(index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/analysis/final")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, _ = load_roi(Path(args.repo))
    G_all = {ds: data[("GT", ds)] for ds in DATASETS}
    rows, pc = build_rows(G_all, specs(), np.random.default_rng(SEED))
    rows.to_csv(out / "rows_final.csv", index=False)
    pc.to_csv(out / "supp_per_component_rho.csv", index=False)

    L = ["# ROI results (final-epoch weights, severity rule b)\n",
         f"Generated by `analysis/final_tables.py` ({time.strftime('%Y-%m-%d %H:%M')}, runtime {time.time() - t0:.0f} s, seed {SEED}, "
         f"{N_BOOT} image-bootstrap resamples).\n",
         "Conventions:\n",
         "- **Pooled** means all samples of the independently trained seeds; **ensemble** means the seeds of a deterministic model, "
         "used as members.\n",
         "- Pooled, ensemble and VLM rows are given as value [95% image-bootstrap CI]. Single-run rows are mean ± SD over seeds.\n",
         "- MAE is computed against the mean of the 10 annotations.\n",
         "- VLM rows are a single run of 10 sampled answers per image and have no pixel maps.\n",
         "\n## Sources found\n",
         md_sources(rows),
         "\n## MAE of the mean image-level score (Table 2)\n", md_rows(rows, 2),
         "\n## Variability agreement (Table 3)\n", md_rows(rows, 3),
         "\n## ρ per component (SD vs rater SD)\n", md_pc(pc)]
    (out / "TABLES_FINAL.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[final_tables] done in {time.time() - t0:.0f}s -> {out}")


def md_sources(rows):
    s = rows[rows.kind.isin(["single", "vlm", "missing"])].pivot_table(index=["group", "method"], columns="dataset", values="seeds",
                                                                       aggfunc="first").reset_index()
    return s.fillna("—").to_markdown(index=False)


def md_pc(pc):
    if pc.empty:
        return "_none_"
    pc = pc.copy()
    pc["ρ"] = [f"{a:.3f} ± {b:.3f}" if np.isfinite(b) else f"{a:.3f} [{c:.3f}, {d:.3f}]" for a, b, c, d in zip(pc.rho, pc.rho_sd, pc.ci_lo, pc.ci_hi)]
    pc["row"] = pc.method + " (" + pc.kind + ")"
    piv = pc.pivot_table(index=["dataset", "component"], columns="row", values="ρ", aggfunc="first")
    return piv.reset_index().to_markdown(index=False)


if __name__ == "__main__":
    main()
