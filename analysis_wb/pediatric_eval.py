#!/usr/bin/env python
"""Pediatric external validation on '21 Ext. (SNUBH-child) (test only). CPU only.

    python analysis_wb/pediatric_eval.py            # default model list (see DEFAULT_MODELS) -> runs/analysis/pediatric/
    python analysis_wb/pediatric_eval.py --model "NAME=RESULT_GLOB[|MAPS_GLOB]" --no-defaults

Default models: the corrected WB HPU-Net (proposed; runs/results/pediatric/wb_hpunet_fixed_b1e-1_w1a_masks_teacher,
4 patient-grouped shards per seed), the paper WB model and the WB two-stage with the revised colour pipeline
(runs/results/two_stage_color_wb); every multi-seed row = seeds 0-2 (K = 3). The script REFUSES to run (exit status 1)
when a default model has fewer than K runs, a 21_ext_child_part0-3 shard without results.pkl, or fewer than 944 photos
in any run's results or maps (--allow-incomplete: provisional run with a warning).

RESULT_GLOB: one directory per run (seed) holding 21_ext_child*_last/ result dirs (results.pkl + easi.csv; several
patient-grouped shards 21_ext_child_partK_last are concatenated). MAPS_GLOB (optional; default = RESULT_GLOB): run
directories whose 21_ext_child*_last/maps/<stem>.npz hold lesion_prob and gt_lesion (main.py test.save_maps, or the
stage-1 maps of baselines/two_stage_wb.py).

Ground truth: 944 photos / 105 patients; sign grades 0-3 from ONE rater (meta_result.pkl; very probably WB test rater
E3, the high-scoring rater) and lesion_area / skin_area masks (annotator unknown). GT area score =
utils.area2score(lesion fraction of the skin mask), GT photo EASI = GT area score x sum of the 4 grades.
Because of the single rater and the rater's scale offset, CORRELATION-based metrics are primary (Spearman rho; also
Pearson r); MAE, bias, ICC(2,1) and weighted kappa are secondary.
  Photo level (n = 944):   per sign AI severity (mean over T) vs grade: Spearman, Pearson, MAE, bias, linear and
                           quadratic weighted kappa of the AI severity rounded to 0-3; area score; composite photo EASI.
  Patient level (n = 105): mean over the patient's photos (no body-region weights exist for these photos).
  95% CIs: patient-cluster bootstrap (1,000 resamples, seed 0) for the photo- and patient-level Spearman rho.
  Pixel level: predicted lesion = lesion_prob >= 0.5 inside the skin mask (same crop/resize/threshold as
  WholeBodyTestDataset), Dice / precision / recall / false-positive fraction of non-lesional skin, micro (pooled
  pixels) and macro (mean over photos), as analysis_wb/wb_eval.py.
Multi-seed models: per seed, mean +- SD over seeds, and the seed ensemble (photo values / lesion probabilities averaged).
Patient identifiers are replaced by anonymous indices in every output.
"""
import argparse
import glob
import os
import pickle
import sys
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
from analysis_wb.wb_eval import agreement, pixel_metrics  # noqa: E402  (read-only import)
from utils import area2score  # noqa: E402

warnings.filterwarnings("ignore")
CHILD = "data/'21 Ext. (SNUBH-child)"
SIGNS = ["Erythema", "Edema/Papulation", "Excoriation", "Lichenification"]
TSC = "runs/results/two_stage_color_wb"  # two-stage with the revised colour pipeline (baselines/two_stage_wb.py --color-fix)
PROPOSED = "Corrected WB HPU-Net, proposed (rule b)"
# (name, result glob, maps glob or None, expected number of runs K). Every multi-seed row pools seeds 0-2 (K = 3).
DEFAULT_MODELS = [
    (PROPOSED, "runs/results/pediatric/wb_hpunet_fixed_b1e-1_w1a_masks_teacher/seed[012]", None, 3),
    ("Paper WB HPU-Net 0.0_whole v0 (rule b)", "runs/results/pediatric/paper_0.0_whole_v0", None, 1),
    ("Two-stage WB-seg + soft ResNet-50, lesion-weighted", f"{TSC}/wbseg_resnet50_soft_lw/seed[012]", f"{TSC}/wbseg/seed[012]", 3),
    ("Two-stage WB-seg + soft ResNet-50, unweighted", f"{TSC}/wbseg_resnet50_soft_uw/seed[012]", None, 3),
]


# ------------------------------------------------------------------------------------------------------------ inputs
def result_dirs(run_dir):
    return sorted(d for d in glob.glob(os.path.join(run_dir, "21_ext_child*_last")) if os.path.isfile(os.path.join(d, "results.pkl")))


def read_run(run_dir):
    """Photo table of one run: index stem; AI_Area, AI_frac, AI_<sign>, AI_EASI; GT_Area, GT_frac, GT_<sign>, GT_EASI."""
    frames = []
    for d in result_dirs(run_dir):
        with open(os.path.join(d, "results.pkl"), "rb") as f:
            r = pickle.load(f)
        names = [str(x).rsplit(".", 1)[0] for x in r["file_names"]]
        f = pd.DataFrame(index=names)
        f["AI_Area"] = np.asarray(r["area"]).mean(1)
        f["AI_frac"] = np.asarray(r["area_frac"]).mean(1)
        sev = np.asarray(r["severity"]).mean(1)
        easi = np.asarray(r["easi"])  # B T C
        gs = np.asarray(r["gt_severity"], dtype=float)[:, 0, :]  # B C (1 rater)
        ga = np.asarray(r["gt_area"], dtype=float).reshape(len(names), -1)[:, 0]
        for k, s in enumerate(SIGNS):
            f[f"AI_{s}"] = sev[:, k]
            f[f"GT_{s}"] = gs[:, k]
        f["AI_EASI"] = easi.sum(-1).mean(1)
        f["GT_Area"] = ga
        f["GT_frac"] = np.asarray(r["gt_area_frac"], dtype=float).reshape(len(names), -1)[:, 0]
        f["GT_EASI"] = ga * gs.sum(1)
        frames.append(f)
    if not frames:
        return None
    df = pd.concat(frames)
    assert not df.index.duplicated().any(), f"duplicate photos across shards in {run_dir}"
    return df


def read_maps(run_dir):
    out = {}
    for d in glob.glob(os.path.join(run_dir, "21_ext_child*_last", "maps")):
        for f in glob.glob(os.path.join(d, "*.npz")):
            out[os.path.basename(f)[:-4]] = f
    return out


_SKIN = {}


def skin_frame(stem, shape):
    """Skin mask in the WholeBodyTestDataset frame (mask_threshold 127, bbox crop, resize to the map, threshold 127)."""
    if stem not in _SKIN:
        m = cv2.imread(f"{CHILD}/labels/skin_area/{stem}.png", 0)
        m = m * (m > 127)
        xs, ys = m.any(0).nonzero()[0], m.any(1).nonzero()[0]
        m = m[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        _SKIN[stem] = cv2.threshold(cv2.resize(m, (shape[1], shape[0])), 127, 255, cv2.THRESH_BINARY)[1] > 0
    assert _SKIN[stem].shape == tuple(shape), (stem, _SKIN[stem].shape, shape)
    return _SKIN[stem]


def pixel_rows(model, maps_per_run, pid):
    rows = []
    stems = sorted(set.intersection(*[set(m) for m in maps_per_run])) if maps_per_run else []
    variants = [(f"seed{k}" if len(maps_per_run) > 1 else "run", [m]) for k, m in enumerate(maps_per_run)]
    if len(maps_per_run) > 1:
        variants.append(("ensemble", maps_per_run))
    for run, maps in variants:
        for s in stems:
            zs = [np.load(m[s]) for m in maps]
            prob = np.mean([z["lesion_prob"].astype(np.float32) for z in zs], 0)
            gt = zs[0]["gt_lesion"].astype(np.float32) >= 0.5
            skin = skin_frame(s, prob.shape)
            pred = (prob >= 0.5) & skin
            gt = gt & skin
            tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
            tn = int(skin.sum()) - tp - fp - fn
            p = np.where(skin, prob, 0).astype(np.float64)
            c = dict(tp=tp, fp=fp, fn=fn, tn=tn, soft_inter=(p * gt).sum(), soft_p=p.sum(), soft_g=gt.sum(),
                     gt_frac=gt.sum() / max(skin.sum(), 1), pred_frac=pred.sum() / max(skin.sum(), 1))
            rows.append(dict(model=model, run=run, photo=s, patient=pid.get(s.split("_")[1], -1), **c, **pixel_metrics(c)))
    return rows


def completeness(loaded, all_stems):
    """Problems that make the pediatric tables incomplete: missing seeds (expected K), a patient-grouped shard without
    results.pkl (e.g. still running; 21_ext_child_part0-3 must all be finished), photos missing from a run's results or
    maps."""
    out = []
    for name, rglob, mglob, k, run_dirs, runs, maps in loaded:
        if k is not None and len(run_dirs) != k:
            out.append(f"{name}: {len(run_dirs)} of {k} runs found ({rglob})")
        for d in run_dirs:
            if glob.glob(os.path.join(d, "21_ext_child_part*")):
                bad = [f"21_ext_child_part{j}_last" for j in range(4)
                       if not os.path.isfile(os.path.join(d, f"21_ext_child_part{j}_last", "results.pkl"))]
                if bad:
                    out.append(f"{name}: {d}: shard(s) without results.pkl: {', '.join(bad)}")
        for (_, v), d in zip(runs, run_dirs):
            n = 0 if v is None else len(all_stems & set(v.index))
            if n != len(all_stems):
                out.append(f"{name}: {d}: {n} of {len(all_stems)} photos in results.pkl")
        for j, m in enumerate(maps):
            n = len(all_stems & set(m))
            if n != len(all_stems):
                out.append(f"{name}: map run {j}: {n} of {len(all_stems)} photos with maps")
    return out


# ----------------------------------------------------------------------------------------------------------- metrics
def kappas(ai, gt):
    a = np.clip(np.rint(np.asarray(ai, float)), 0, 3).astype(int)
    g = np.clip(np.rint(np.asarray(gt, float)), 0, 3).astype(int)
    return dict(kappa_lin=cohen_kappa_score(a, g, weights="linear", labels=[0, 1, 2, 3]),
                kappa_quad=cohen_kappa_score(a, g, weights="quadratic", labels=[0, 1, 2, 3]),
                exact_agree=(a == g).mean())


def cluster_boot_rho(ai, gt, groups, n_boot=1000, seed=0):
    ai, gt, groups = np.asarray(ai, float), np.asarray(gt, float), np.asarray(groups)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        ix = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug), replace=True)])
        if np.std(ai[ix]) > 0 and np.std(gt[ix]) > 0:
            out.append(stats.spearmanr(ai[ix], gt[ix])[0])
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def evaluate(label, run, df, pid, rows, n_boot):
    groups = df.index.map(lambda s: pid[s.split("_")[1]]).values
    for comp in ["EASI", "Area", "frac"] + SIGNS:
        a = agreement(df[f"AI_{comp}"], df[f"GT_{comp}"])
        lo, hi = cluster_boot_rho(df[f"AI_{comp}"], df[f"GT_{comp}"], groups, n_boot)
        r = dict(model=label, run=run, level="photo", component=comp, rho_lo=lo, rho_hi=hi, **a)
        if comp in SIGNS:
            r.update(kappas(df[f"AI_{comp}"], df[f"GT_{comp}"]))
        rows.append(r)
    pat = df.assign(patient=groups).groupby("patient").mean(numeric_only=True)
    for comp in ["EASI", "Area"] + SIGNS:
        a = agreement(pat[f"AI_{comp}"], pat[f"GT_{comp}"])
        lo, hi = cluster_boot_rho(pat[f"AI_{comp}"], pat[f"GT_{comp}"], pat.index.values, n_boot)
        rows.append(dict(model=label, run=run, level="patient", component=comp, rho_lo=lo, rho_hi=hi, **a))


# -------------------------------------------------------------------------------------------------------------- main
def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="NAME=RESULT_GLOB[|MAPS_GLOB] (repeatable)")
    ap.add_argument("--no-defaults", action="store_true")
    ap.add_argument("--out", default="runs/analysis/pediatric")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-pixels", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="run even if a model has missing seeds / shards / photos (provisional; default: refuse)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    stems = sorted(x.rsplit(".", 1)[0] for x in os.listdir(f"{CHILD}/images"))
    pid = {p: k for k, p in enumerate(sorted({s.split("_")[1] for s in stems}))}  # anonymous patient index

    models = [] if args.no_defaults else list(DEFAULT_MODELS)
    for spec in args.model:
        name, _, rest = spec.partition("=")
        rg, _, mg = rest.partition("|")
        models.append((name, rg, mg or None, None))

    loaded = []
    for name, rglob, mglob, k in models:
        run_dirs = sorted(d for d in glob.glob(rglob) if os.path.isdir(d))
        runs = [(os.path.basename(d) if len(run_dirs) > 1 else "run", read_run(d)) for d in run_dirs]
        map_dirs = sorted(d for d in glob.glob(mglob or rglob) if os.path.isdir(d))
        maps = [m for m in (read_maps(d) for d in map_dirs) if m]
        loaded.append((name, rglob, mglob, k, run_dirs, runs, maps))
    problems = completeness(loaded, set(stems))
    if problems:
        msg = "\n  ".join(problems)
        if not args.allow_incomplete:
            raise SystemExit(f"[pediatric_eval] REFUSING to run: incomplete inputs (all {len(stems)} photos of every run of every "
                             f"model are required; --allow-incomplete for a provisional run):\n  {msg}")
        print(f"[pediatric_eval] WARNING, provisional run with incomplete inputs:\n  {msg}")

    agree, pix, found, photo_tables = [], [], [], []
    for name, rglob, mglob, k, run_dirs, runs, maps in loaded:
        runs = [(r, v) for r, v in runs if v is not None]
        if not runs and not maps:
            continue
        n_photos = [len(v) for _, v in runs]
        found.append((name, rglob, mglob or "", [r for r, _ in runs], n_photos, len(maps)))
        for r, v in runs:
            evaluate(name, r, v, pid, agree, args.n_boot)
            photo_tables.append(v.assign(model=name, run=r, patient=v.index.map(lambda s: pid[s.split("_")[1]])))
        if len(runs) > 1:
            common = sorted(set.intersection(*[set(v.index) for _, v in runs]))
            ens = sum(v.loc[common] for _, v in runs) / len(runs)
            evaluate(name, "ensemble", ens, pid, agree, args.n_boot)
        if maps and not args.no_pixels:
            pix += pixel_rows(name, maps, pid)

    A = pd.DataFrame(agree)
    if len(A):
        seeds = A[A["run"].str.startswith("seed")]
        if len(seeds):
            keys = ["model", "level", "component"]
            g = seeds.groupby(keys, sort=False)
            num = [c for c in A.columns if c not in keys + ["run"]]
            ms = g[num].mean()[g.size() > 1].reset_index().assign(run="seed_mean")
            sd = g[num].std()[g.size() > 1].add_suffix("_sd").reset_index()
            A = pd.concat([A, ms.merge(sd, on=keys)], ignore_index=True)
        A.to_csv(f"{args.out}/pediatric_agreement.csv", index=False)
    if photo_tables:  # anonymised photo table: photo index instead of the file stem
        P = pd.concat(photo_tables)
        P.index = P.index.map({s: i for i, s in enumerate(stems)})
        P.rename_axis("photo_idx").to_csv(f"{args.out}/pediatric_photo_values.csv")
    X = pd.DataFrame(pix)
    S = pd.DataFrame()
    if len(X):
        X.assign(photo=X["photo"].map({s: i for i, s in enumerate(stems)})).to_csv(f"{args.out}/pediatric_pixel_photo.csv", index=False)
        out = []
        for (m, r), g in X.groupby(["model", "run"], sort=False):
            tot = {k: g[k].sum() for k in ("tp", "fp", "fn", "tn", "soft_inter", "soft_p", "soft_g")}
            rec = dict(model=m, run=r, n_photos=len(g), gt_frac_mean=g["gt_frac"].mean(), pred_frac_mean=g["pred_frac"].mean())
            rec.update({f"{k}_micro": v for k, v in pixel_metrics(tot).items()})
            rec.update({f"{k}_macro": g[k].mean() for k in ("dice", "precision", "recall", "fp_fraction", "soft_dice")})
            out.append(rec)
        S = pd.DataFrame(out)
        seeds = S[S["run"].str.startswith("seed")]
        if len(seeds):
            g = seeds.groupby("model", sort=False)
            num = [c for c in S.columns if c not in ("model", "run")]
            S = pd.concat([S, g[num].mean()[g.size() > 1].reset_index().assign(run="seed_mean")], ignore_index=True)
        S.to_csv(f"{args.out}/pediatric_pixel_summary.csv", index=False)
    write_report(args.out, A, S, found)
    print(f"[pediatric_eval] {len(found)} model(s) -> {args.out}/REPORT.md")


def write_report(out, A, S, found):
    L = ["# Pediatric external validation ('21 Ext. SNUBH-child; analysis_wb/pediatric_eval.py)", "",
         "944 photos / 105 patients (test only). GT sign grades come from a SINGLE rater (very probably E3, "
         "the WB test rater who scores higher than E1/E2) and lesion/skin masks of unknown annotator. "
         "**Correlation-based metrics (Spearman ρ) are primary**; MAE/bias/ICC/κ are secondary because of the rater's "
         "scale offset. GT area score = area2score(lesion fraction of the skin mask); GT photo EASI = GT area score × Σ "
         "grades. Patient level = mean over the patient's photos (no region weights for these photos). ρ CIs: "
         "patient-cluster bootstrap. κ = weighted kappa of the AI severity rounded to 0–3 vs the grade. Multi-seed "
         "models: per seed, seed_mean (± SD) and the seed ensemble. Severity rule (b) for all HPU-Nets; the two-stage "
         "variants use baselines/two_stage_wb.py with the revised colour pipeline (lw = lesion-area-weighted tile "
         "aggregation, uw = unweighted). Proposed = corrected WB HPU-Net. Multi-seed rows: seeds 0-2.", "",
         "## Models found", "", "| Model | Result glob | Maps glob | Runs | Photos per run | Map runs |", "|---|---|---|---|---|---|"]
    for name, rg, mg, runs, n, nm in found:
        L.append(f"| {name} | `{rg}` | `{mg}` | {', '.join(runs)} | {', '.join(map(str, n))} | {nm} |")
    if not found:
        L.append("| (none yet: run scripts_rev/pediatric_test.sh / baselines/two_stage_wb.py, see their queue lines) | | | | | |")
    L.append("")
    if len(A):
        show = A[A["run"].isin(["ensemble", "seed_mean", "run"])]
        for level, title in (("photo", "Photo level (n = 944)"), ("patient", "Patient level (n = 105)")):
            L += [f"## {title}: composite EASI and area score", "",
                  "| Model | Run | EASI ρ [95% CI] | EASI r | EASI MAE | EASI bias | EASI ICC(2,1) | Area ρ | Area MAE | mean AI / GT EASI |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for (m, r), g in show[show.level == level].groupby(["model", "run"], sort=False):
                g = g.set_index("component")
                e, a = g.loc["EASI"], g.loc["Area"]
                L.append(f"| {m} | {r} | {fmt(e.get('spearman_rho'))} [{fmt(e['rho_lo'])}, {fmt(e['rho_hi'])}] | {fmt(e.get('pearson_r'))} | "
                         f"{fmt(e['MAE'])} | {fmt(e['bias'])} | {fmt(e.get('ICC2_1'))} | {fmt(a.get('spearman_rho'))} | {fmt(a['MAE'])} | "
                         f"{fmt(e['mean_ai'])} / {fmt(e['mean_ref'])} |")
            L.append("")
            L += [f"## {title}: sign severity, Spearman ρ [95% CI] / MAE" + (" / κ_quad" if level == "photo" else ""), "",
                  "| Model | Run | " + " | ".join(SIGNS) + " | mean AI / GT grade |", "|---|---|" + "---|" * len(SIGNS) + "---|"]
            for (m, r), g in show[show.level == level].groupby(["model", "run"], sort=False):
                g = g.set_index("component")
                cells = []
                for s in SIGNS:
                    x = g.loc[s]
                    c = f"{fmt(x.get('spearman_rho'))} [{fmt(x['rho_lo'])}, {fmt(x['rho_hi'])}] / {fmt(x['MAE'])}"
                    if level == "photo":
                        c += f" / {fmt(x.get('kappa_quad'))}"
                    cells.append(c)
                means = ", ".join(f"{fmt(g.loc[s, 'mean_ai'])}/{fmt(g.loc[s, 'mean_ref'])}" for s in SIGNS)
                L.append(f"| {m} | {r} | " + " | ".join(cells) + f" | {means} |")
            L.append("")
    if len(S):
        L += ["## Pixel-level lesion segmentation (inside the skin mask)", "",
              "Prediction = lesion probability ≥ 0.5 (HPU-Net: fraction of MC samples lesional; two-stage: blended stage-1 "
              "probability). micro = pooled pixels, macro = mean over photos; FPF = FP / non-lesional skin.", "",
              "| Model | Run | Photos | Dice micro | Dice macro | Precision | Recall | FPF | Soft Dice | GT frac | Pred frac |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in S.iterrows():
            L.append(f"| {r['model']} | {r['run']} | {r['n_photos']:.0f} | {fmt(r['dice_micro'])} | {fmt(r['dice_macro'])} | "
                     f"{fmt(r['precision_micro'])} | {fmt(r['recall_micro'])} | {fmt(r['fp_fraction_micro'], 3)} | "
                     f"{fmt(r['soft_dice_micro'])} | {fmt(r['gt_frac_mean'])} | {fmt(r['pred_frac_mean'])} |")
        L.append("")
    L += ["## Files", "", "`pediatric_agreement.csv` (all metrics, per seed / seed_mean / ensemble), "
          "`pediatric_photo_values.csv` (anonymised photo index), `pediatric_pixel_photo.csv`, `pediatric_pixel_summary.csv`.", ""]
    with open(f"{out}/REPORT.md", "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
