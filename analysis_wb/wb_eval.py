#!/usr/bin/env python
"""Whole-body (WB) evaluation of AI-EASI against the three WB dermatologists + pixel-level lesion metrics.

    python analysis_wb/wb_eval.py                      # the reported models (DEFAULT_MODELS) -> runs/analysis/wb/
    python analysis_wb/wb_eval.py --model "NAME=runs/results/<exp>/seed[012]:_last" --no-defaults --out <dir>

--model NAME=RUN_GLOB:SUFFIX   each directory matching RUN_GLOB is one run (seed) holding <ds>SUFFIX/ result dirs,
                               <ds> in 20_int, 20_ext (easi.csv, results.pkl), 20_ext_whole_holdout,
                               20_ext_whole_selected (results.pkl + maps/*.npz from scripts_rev/wb_test.sh).

Expert GT: paper_results/Results_expert+AI.xlsx, per-rater sheets (photo-level EASI, Area, sign grades, Weight).
Raters are anonymised by sheet position: E1, E2, E3 = the 1st, 2nd and 3rd per-rater sheet. E3 also graded the
SNUBH-adult training photos (피부질환_metadata.xlsx), so for models trained with SNUBH labels E3 is NOT independent:
  primary reference   = mean(E1, E2) ("E12")
  secondary reference = mean(E1, E2, E3) ("E123"); AI vs E3 is reported separately and flagged.

Aggregation = stat/temp3.py: per patient, HN = (3 HN_front + HN_rear) / 4, Trunk / Arm / Leg = mean over the region's
photos, Total = sum_photos weight(Weight) x photo EASI with the sheet `weight` (HN_front .075, HN_rear .025,
Trunk_front/rear .15, Arm_front/rear .05 per photo, Leg_front/rear .2) = 0.1 HN + 0.3 Trunk + 0.2 Arm + 0.4 Leg
(checked against the sheets' 합계 columns). Photo AI-EASI = row sum of easi.csv (mean over MC samples).

Metrics per level (photo n = 140, region / patient n = 14) and cohort (all 14, int = 10 SNU, ext = 4 SNUBH):
ICC(2,1) (pingouin ICC2, absolute agreement, single rater) with 95% CI, MAE, Bland-Altman bias (AI - ref) and 95%
limits of agreement, Pearson r, Spearman rho, and for the patient total linear/quadratic weighted kappa on the
Leshem et al. 2015 EASI bands (0 clear, 0.1-1 almost clear, 1.1-7 mild, 7.1-21 moderate, 21.1-50 severe, >50 very
severe). Photos are clustered within patients (photo-level CIs are optimistic); n = 4 (ext) is descriptive only.
Multi-seed models: per seed, mean +- SD over seeds, and the seed ensemble (photo values averaged over seeds).

Pixel level (20_ext_whole holdout = 4 unseen SNUBH patient groups; selected = the 36 masked 20_ext test photos):
predicted lesion = MC lesion probability >= 0.5 (majority of samples; lesion = sum of sign grades >= threshold),
evaluated inside the skin mask (labels/skin_area, same crop/resize as WholeBodyTestDataset): Dice, precision,
recall, false-positive fraction FP / (non-lesional skin), soft Dice (probabilities), per photo (macro) and pooled
over pixels (micro); per anatomical site for `selected` (Site column of 피부질환_metadata_selected.xlsx; the photo
code P## does NOT map to a site consistently across patients, so holdout photos have no site).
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
from pingouin import intraclass_corr
from scipy import stats
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
EXPERT_XLSX = "paper_results/Results_expert+AI.xlsx"
RATERS = {"E1": 0, "E2": 1, "E3": 2}  # sheet positions of the per-rater sheets in EXPERT_XLSX (Expert 1, 2, 3)
SIGNS = ["Erythema", "Edema/Papulation", "Excoriation", "Lichenification"]
REGIONS = ["HN", "Trunk", "Arm", "Leg", "Total"]
SNUBH = "data/'20 Ext. (SNUBH-adult)"
LESHEM = [0.0, 1.0, 7.0, 21.0, 50.0]  # upper bounds of clear / almost clear / mild / moderate / severe


# ----------------------------------------------------------------------------------------------------------- experts
def load_experts():
    """Long photo table: ID, Photo, Weight, cohort, and per rater E{k}_{EASI,Area,<sign>}; weight table."""
    w = pd.read_excel(EXPERT_XLSX, sheet_name="weight", header=None)
    weight = dict(zip(w[0], w[1]))
    base = None
    for e, sheet in RATERS.items():
        df = pd.read_excel(EXPERT_XLSX, sheet_name=sheet)
        df["ID"] = df["ID"].ffill()
        sums = df.dropna(subset=["Sum"]).set_index("ID")["Sum"]
        df = df.rename(columns={"EASI_score": f"{e}_EASI", "Area": f"{e}_Area", **{s: f"{e}_{s}" for s in SIGNS}})
        cols = [f"{e}_EASI", f"{e}_Area"] + [f"{e}_{s}" for s in SIGNS]
        if base is None:
            base = df[["ID", "Photo", "Weight"] + cols].copy()
        else:
            assert (base["Photo"].values == df["Photo"].values).all() and (base["Weight"].values == df["Weight"].values).all()
            base[cols] = df[cols].values
        base[f"{e}_sheet_total"] = base["ID"].map(sums)
    base["Photo"] = base["Photo"].astype(str)
    base["cohort"] = np.where(base["ID"].astype(str).str.startswith("H1_"), "ext", "int")
    base["w"] = base["Weight"].map(weight)
    assert base["w"].notna().all()
    return base, weight


def aggregate(photo, value_col):
    """temp3.py aggregation of one photo-level column -> DataFrame index ID, columns REGIONS."""
    rows = {}
    for pid, g in photo.groupby("ID", sort=False):
        v, wt = g[value_col], g["Weight"]
        rows[pid] = {
            "HN": (3 * v[wt == "HN_front"].item() + v[wt == "HN_rear"].item()) / 4,
            "Trunk": v[wt.str.startswith("Trunk")].mean(),
            "Arm": v[wt.str.startswith("Arm")].mean(),
            "Leg": v[wt.str.startswith("Leg")].mean(),
            "Total": (v * g["w"]).sum(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# ---------------------------------------------------------------------------------------------------------- metrics
def leshem(x):
    x = np.asarray(x, dtype=float)
    return np.where(x <= 0, 0, np.searchsorted(LESHEM[1:], x, side="left") + 1)


def agreement(ai, ref, kappa=False):
    ai, ref = np.asarray(ai, float), np.asarray(ref, float)
    ok = np.isfinite(ai) & np.isfinite(ref)
    ai, ref = ai[ok], ref[ok]
    n = len(ai)
    out = {"n": n}
    d = ai - ref
    out.update(MAE=np.abs(d).mean(), bias=d.mean(), LoA_low=d.mean() - 1.96 * d.std(ddof=1), LoA_high=d.mean() + 1.96 * d.std(ddof=1))
    out["mean_ai"], out["mean_ref"] = ai.mean(), ref.mean()
    if n >= 3 and np.std(ai) > 0 and np.std(ref) > 0:
        out["pearson_r"] = stats.pearsonr(ai, ref)[0]
        out["spearman_rho"] = stats.spearmanr(ai, ref)[0]
        long = pd.DataFrame({"t": np.r_[np.arange(n), np.arange(n)], "r": ["a"] * n + ["b"] * n, "v": np.r_[ai, ref]})
        icc = intraclass_corr(data=long, targets="t", raters="r", ratings="v").set_index("Type").loc["ICC2"]
        out["ICC2_1"], (out["ICC_lo"], out["ICC_hi"]) = icc["ICC"], icc["CI95%"]
    if kappa:
        a, b = leshem(ai), leshem(ref)
        out["band_agree"] = (a == b).mean()
        if len(set(a) | set(b)) > 1:
            out["kappa_lin"] = cohen_kappa_score(a, b, weights="linear", labels=list(range(6)))
            out["kappa_quad"] = cohen_kappa_score(a, b, weights="quadratic", labels=list(range(6)))
    return out


# ------------------------------------------------------------------------------------------------------- AI results
def read_run(run_dir, suffix):
    """Photo-level AI values of one run: DataFrame index photo stem, columns AI_EASI, AI_Area, AI_<sign>."""
    frames = []
    for ds in ("20_int", "20_ext"):
        d = os.path.join(run_dir, f"{ds}{suffix}")
        if not os.path.isfile(os.path.join(d, "easi.csv")):
            return None
        e = pd.read_csv(os.path.join(d, "easi.csv"), index_col=0)
        e.index = [str(i).rsplit(".", 1)[0] for i in e.index]
        f = pd.DataFrame({"AI_EASI": e[SIGNS].sum(1)}, index=e.index)
        pk = os.path.join(d, "results.pkl")
        if os.path.isfile(pk):
            with open(pk, "rb") as fh:
                r = pickle.load(fh)
            names = [str(x).rsplit(".", 1)[0] for x in r.get("file_names", e.index)]
            assert list(names) == list(e.index), f"order mismatch in {d}"
            f["AI_Area"] = np.asarray(r["area"]).mean(1)
            sev = np.asarray(r["severity"]).mean(1)
            for k, s in enumerate(SIGNS):
                f[f"AI_{s}"] = sev[:, k]
        frames.append(f)
    return pd.concat(frames)


# Reported models (name, run glob, suffix); final-epoch weights (_last), severity rule (b): the submitted whole-body
# model re-tested, and the proposed whole-body model = the corrected HPU-Net (beta 0.1) fine-tuned on whole-body data
# (30 epochs, seeds 0-2).
PROPOSED_WB = "wb_hpunet_fixed_b1e-1_w1a_masks_teacher"
DEFAULT_MODELS = [
    ("paper_ref_last (re-test, rule b)", "runs/results/wb_paper_ref/0.0_whole_v0", "_last"),
    (f"{PROPOSED_WB}_last", f"runs/results/{PROPOSED_WB}/seed[012]", "_last"),
]


# ----------------------------------------------------------------------------------------------------- pixel level
_SKIN = {}


def skin_frame(stem, shape):
    """Skin mask in the WholeBodyTestDataset frame (bbox crop of skin>127, resize to the map shape, threshold 127)."""
    if stem not in _SKIN:
        m = cv2.imread(f"{SNUBH}/labels/skin_area/{stem}.png", 0)
        m = m * (m > 127)
        xs, ys = m.any(0).nonzero()[0], m.any(1).nonzero()[0]
        m = m[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        _SKIN[stem] = cv2.threshold(cv2.resize(m, (shape[1], shape[0])), 127, 255, cv2.THRESH_BINARY)[1] > 0
    assert _SKIN[stem].shape == tuple(shape), (stem, _SKIN[stem].shape, shape)
    return _SKIN[stem]


def pixel_counts(prob, gt, skin):
    pred = (prob >= 0.5) & skin
    gt = (gt >= 0.5) & skin
    tp, fp, fn = (pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()
    tn = skin.sum() - tp - fp - fn
    p = np.where(skin, prob, 0).astype(np.float64)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, soft_inter=(p * gt).sum(), soft_p=p.sum(), soft_g=gt.sum(),
                skin=skin.sum(), gt_frac=gt.sum() / skin.sum(), pred_frac=pred.sum() / skin.sum())


def pixel_metrics(c):
    tp, fp, fn, tn = (float(c[k]) for k in ("tp", "fp", "fn", "tn"))
    return dict(
        dice=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan,
        precision=tp / (tp + fp) if tp + fp > 0 else np.nan,
        recall=tp / (tp + fn) if tp + fn > 0 else np.nan,
        fp_fraction=fp / (fp + tn) if fp + tn > 0 else np.nan,
        soft_dice=2 * c["soft_inter"] / (c["soft_p"] + c["soft_g"]) if (c["soft_p"] + c["soft_g"]) > 0 else np.nan,
    )


def read_maps(run_dirs, ds, suffix):
    """Per run: {photo stem: npz path} of <run>/<ds><suffix>/maps/."""
    per_run = []
    for rd in run_dirs:
        files = sorted(glob.glob(os.path.join(rd, f"{ds}{suffix}", "maps", "*.npz")))
        if files:
            per_run.append({os.path.basename(f)[:-4]: f for f in files})
    return per_run


def pixel_eval(model, run_dirs, suffix, sites):
    rows = []
    for ds in ("20_ext_whole_holdout", "20_ext_whole_selected"):
        per_run = read_maps(run_dirs, ds, suffix)
        if not per_run:
            continue
        stems = sorted(set.intersection(*[set(r) for r in per_run]))
        variants = [(f"seed{k}" if len(per_run) > 1 else "run", [r]) for k, r in enumerate(per_run)]
        if len(per_run) > 1:
            variants.append(("ensemble", per_run))
        for run, maps in variants:
            for s in stems:
                probs = [np.load(m[s]) for m in maps]
                prob = np.mean([z["lesion_prob"].astype(np.float32) for z in probs], 0)
                gt = probs[0]["gt_lesion"].astype(np.float32)
                c = pixel_counts(prob, gt, skin_frame(s, prob.shape))
                rows.append(dict(model=model, run=run, split=ds.replace("20_ext_whole_", ""), photo=s,
                                 site=sites.get(s, ""), **c, **pixel_metrics(c)))
    return rows


def summarise_pixels(df):
    out = []
    keys = ["model", "run", "split"]

    def block(g, extra):
        tot = {k: g[k].sum() for k in ("tp", "fp", "fn", "tn", "soft_inter", "soft_p", "soft_g")}
        micro = pixel_metrics(tot)
        rec = dict(extra, n_photos=len(g), gt_frac_mean=g["gt_frac"].mean(), pred_frac_mean=g["pred_frac"].mean(),
                   frac_MAE=(g["pred_frac"] - g["gt_frac"]).abs().mean())
        rec.update({f"{k}_micro": v for k, v in micro.items()})
        rec.update({f"{k}_macro": g[k].mean() for k in ("dice", "precision", "recall", "fp_fraction", "soft_dice")})
        return rec
    for (m, r, sp), g in df.groupby(keys, sort=False):
        out.append(block(g, dict(model=m, run=r, split=sp, site="all")))
        if sp == "selected":
            for site, gs in g.groupby("site"):
                out.append(block(gs, dict(model=m, run=r, split=sp, site=site)))
    out = pd.DataFrame(out)
    seeds = out[out["run"].str.startswith("seed")]
    if len(seeds):  # mean over seeds (multi-seed models only)
        g = seeds.groupby(["model", "split", "site"], sort=False)
        num = [c for c in out.columns if c not in ("model", "run", "split", "site")]
        mean = g[num].mean()[g.size() > 1].reset_index().assign(run="seed_mean")
        out = pd.concat([out, mean[out.columns]], ignore_index=True)
    return out


# ------------------------------------------------------------------------------------------------------------- main
def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="NAME=RUN_GLOB:SUFFIX (repeatable)")
    ap.add_argument("--no-defaults", action="store_true")
    ap.add_argument("--out", default="runs/analysis/wb")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    photo, weight = load_experts()
    # sanity: the temp3 aggregation of the sheets reproduces their patient totals
    for e in RATERS:
        tot = aggregate(photo, f"{e}_EASI")["Total"]
        ref = photo.groupby("ID", sort=False)[f"{e}_sheet_total"].first()
        assert np.allclose(tot.values, ref.loc[tot.index].values), e
    for comp in ["EASI", "Area"] + SIGNS:
        photo[f"E12_{comp}"] = photo[[f"E1_{comp}", f"E2_{comp}"]].mean(1)
        photo[f"E123_{comp}"] = photo[[f"E1_{comp}", f"E2_{comp}", f"E3_{comp}"]].mean(1)

    models = [] if args.no_defaults else list(DEFAULT_MODELS)
    for spec in args.model:
        name, _, rest = spec.partition("=")
        rglob, _, suf = rest.rpartition(":") if ":" in rest else (rest, "", "")
        models.append((name, rglob, suf))

    sel = pd.read_excel(f"{SNUBH}/classes/피부질환_metadata_selected.xlsx")
    sites = dict(zip(sel["Photo"].astype(str), sel["Site"]))

    agree, photo_vals, patient_vals, pix_rows = [], [], [], []
    refs = {"E12": "primary", "E123": "secondary", "E1": "single", "E2": "single", "E3": "single (non-independent for +SNUBH)"}

    def evaluate(label, run, vals, kind="AI"):
        """vals: DataFrame indexed by photo with <kind>_EASI (+ components)."""
        p = photo.copy()
        for c in vals.columns:
            p[c] = p["Photo"].map(vals[c])
        # Every expert-scored photo of every patient must have an AI value: the regional means and the weighted total
        # would otherwise silently drop the missing photos.
        missing = p[f"{kind}_EASI"].isna()
        if missing.any():
            raise ValueError(f"{label}/{run}: {int(missing.sum())} expert photos of {p.loc[missing, 'ID'].nunique()} patient(s) "
                             "have no AI value; refusing to aggregate incomplete patients")
        agg_ai = aggregate(p, f"{kind}_EASI")
        pv = p[["ID", "Photo", "Weight", "cohort", f"{kind}_EASI"]].assign(model=label, run=run)
        photo_vals.append(pv)
        patient_vals.append(agg_ai.assign(model=label, run=run))
        for ref in refs:
            agg_ref = aggregate(p, f"{ref}_EASI")
            for cohort in ("all", "int", "ext"):
                pm = p if cohort == "all" else p[p["cohort"] == cohort]
                ids = agg_ref.index if cohort == "all" else [i for i in agg_ref.index if (str(i).startswith("H1_")) == (cohort == "ext")]
                agree.append(dict(model=label, run=run, reference=ref, role=refs[ref], cohort=cohort, level="photo", region="photo",
                                  **agreement(pm[f"{kind}_EASI"], pm[f"{ref}_EASI"])))
                for reg in REGIONS:
                    agree.append(dict(model=label, run=run, reference=ref, role=refs[ref], cohort=cohort,
                                      level="patient" if reg == "Total" else "region", region=reg,
                                      **agreement(agg_ai.loc[ids, reg], agg_ref.loc[ids, reg], kappa=reg == "Total")))
            if f"{kind}_Area" in p and ref in ("E12", "E123"):
                for comp in ["Area"] + SIGNS:
                    agree.append(dict(model=label, run=run, reference=ref, role=refs[ref], cohort="all", level="component",
                                      region=comp, **agreement(p[f"{kind}_{comp}"], p[f"{ref}_{comp}"])))

    # expert reference rows (human range): each pair, and each rater vs the mean of the other two
    for a, b in (("E1", "E2"), ("E1", "E3"), ("E2", "E3")):
        agg_a, agg_b = aggregate(photo, f"{a}_EASI"), aggregate(photo, f"{b}_EASI")
        for cohort in ("all", "int", "ext"):
            pm = photo if cohort == "all" else photo[photo["cohort"] == cohort]
            ids = agg_a.index if cohort == "all" else [i for i in agg_a.index if (str(i).startswith("H1_")) == (cohort == "ext")]
            agree.append(dict(model=f"expert {a} vs {b}", run="-", reference=b, role="expert pair", cohort=cohort, level="photo",
                              region="photo", **agreement(pm[f"{a}_EASI"], pm[f"{b}_EASI"])))
            for reg in REGIONS:
                agree.append(dict(model=f"expert {a} vs {b}", run="-", reference=b, role="expert pair", cohort=cohort,
                                  level="patient" if reg == "Total" else "region", region=reg,
                                  **agreement(agg_a.loc[ids, reg], agg_b.loc[ids, reg], kappa=reg == "Total")))
    for e in RATERS:
        others = [o for o in RATERS if o != e]
        p = photo.copy()
        p["O_EASI"] = photo[[f"{o}_EASI" for o in others]].mean(1)
        agg_e, agg_o = aggregate(photo, f"{e}_EASI"), aggregate(p, "O_EASI")
        lab = f"expert {e} vs mean({', '.join(others)})"
        agree.append(dict(model=lab, run="-", reference="mean(" + "+".join(others) + ")", role="leave-one-out",
                          cohort="all", level="photo", region="photo", **agreement(photo[f"{e}_EASI"], p["O_EASI"])))
        for reg in REGIONS:
            agree.append(dict(model=lab, run="-", reference="mean(" + "+".join(others) + ")", role="leave-one-out",
                              cohort="all", level="patient" if reg == "Total" else "region", region=reg,
                              **agreement(agg_e[reg], agg_o[reg], kappa=reg == "Total")))

    found = []
    for name, rglob, suf in models:
        run_dirs = sorted(d for d in glob.glob(rglob) if os.path.isdir(d))
        runs = [(os.path.basename(d), read_run(d, suf)) for d in run_dirs]
        runs = [(r, v) for r, v in runs if v is not None]
        pix = pixel_eval(name, run_dirs, suf, sites) if run_dirs else []
        if not runs and not pix:
            continue
        found.append((name, rglob, suf, [r for r, _ in runs]))
        for r, v in runs:
            evaluate(name, r, v)
        if len(runs) > 1:
            ens = sum(v for _, v in runs) / len(runs)
            evaluate(name, "ensemble", ens)
        pix_rows += pix

    A = pd.DataFrame(agree)
    # mean +- SD over seeds for multi-seed models
    seedrows = A[A["run"].str.startswith("seed")]
    if len(seedrows):
        g = seedrows.groupby(["model", "reference", "role", "cohort", "level", "region"], sort=False)
        num = [c for c in A.columns if c not in ("model", "run", "reference", "role", "cohort", "level", "region")]
        cnt = g.size()
        m, s = g[num].mean(), g[num].std()
        multi = cnt[cnt > 1].index
        if len(multi):
            ms = m.loc[multi].add_suffix("").reset_index().assign(run="seed_mean")
            sd = s.loc[multi].add_suffix("_sd").reset_index()
            A = pd.concat([A, ms.merge(sd, on=["model", "reference", "role", "cohort", "level", "region"])], ignore_index=True)
    A.to_csv(f"{args.out}/wb_agreement.csv", index=False)
    if photo_vals:
        pd.concat(photo_vals).to_csv(f"{args.out}/wb_photo_values.csv", index=False)
        pd.concat(patient_vals).rename_axis("ID").to_csv(f"{args.out}/wb_patient_values.csv")
    expert_cols = ["ID", "Photo", "Weight", "cohort"] + [f"{e}_{c}" for e in ("E1", "E2", "E3", "E12", "E123") for c in ["EASI", "Area"] + SIGNS]
    photo[expert_cols].to_csv(f"{args.out}/wb_expert_photo_values.csv", index=False)
    P = pd.DataFrame(pix_rows)
    PS = summarise_pixels(P) if len(P) else pd.DataFrame()
    if len(P):
        P.to_csv(f"{args.out}/wb_pixel_photo.csv", index=False)
        PS.to_csv(f"{args.out}/wb_pixel_summary.csv", index=False)

    write_report(args.out, A, PS, found)
    print(f"[wb_eval] {len(found)} model(s) -> {args.out}/REPORT_WB.md")


def ci(r):
    return f"{fmt(r.get('ICC2_1'))} [{fmt(r.get('ICC_lo'))}, {fmt(r.get('ICC_hi'))}]" if pd.notna(r.get("ICC2_1")) else ""


def row_line(r, kappa=False, show_ref=False):
    name = f"{r['model']} vs {r['reference']}" if show_ref else r["model"]
    s = f"| {name} | {r['run']} | {r['n']:.0f} | {ci(r)} | {fmt(r['MAE'])} | {fmt(r['bias'])} | {fmt(r['LoA_low'])} to {fmt(r['LoA_high'])} | {fmt(r.get('spearman_rho'))}"
    if kappa:
        s += f" | {fmt(r.get('kappa_lin'))} / {fmt(r.get('kappa_quad'))}"
    return s + " |"


def write_report(out, A, PS, found):
    L = ["# Whole-body AI-EASI evaluation (analysis_wb/wb_eval.py)", "",
         "Raters anonymised: E1, E2, E3 (E3 = the rater of the SNUBH-adult training grades). "
         "**Primary reference = mean(E1, E2)**; mean(E1–E3) secondary; AI vs E3 is not independent for models "
         "trained on SNUBH photos and is listed separately. Aggregation as stat/temp3.py "
         "(HN = (3·front + rear)/4; Trunk/Arm/Leg = means; Total = 0.1 HN + 0.3 Trunk + 0.2 Arm + 0.4 Leg). "
         "ICC = ICC(2,1) with 95% CI; bias/LoA = Bland–Altman (AI − reference); κ = linear / quadratic weighted kappa on "
         "the Leshem EASI bands. Photos are clustered within patients; ext (n = 4 patients) is descriptive only. "
         "Variability metrics are not reported for WB (single-rater WB labels).", "",
         "## Models found", "", "| Model | Run glob | Suffix | Runs |", "|---|---|---|---|"]
    for name, rglob, suf, runs in found:
        L.append(f"| {name} | `{rglob}` | `{suf}` | {', '.join(runs) or 'pixel maps only'} |")
    L.append("")
    hdr = "| Model | Run | n | ICC(2,1) [95% CI] | MAE | Bias | 95% LoA | Spearman ρ |"
    sep = "|---|---|---|---|---|---|---|---|"
    def table(title, sel, kappa=False, show_ref=False):
        L.extend([f"### {title}", "", hdr + (" κ lin / quad |" if kappa else ""), sep + ("---|" if kappa else "")])
        for _, r in sel.iterrows():
            L.append(row_line(r, kappa, show_ref))
        L.append("")
    show = A
    for cohort, label in (("all", "all 14 patients"), ("int", "SNU internal, 10 patients"), ("ext", "SNUBH external, 4 patients")):
        L.append(f"## Agreement, {label}")
        L.append("")
        ai = show[(show["cohort"] == cohort) & ~show["model"].str.startswith("expert")]
        ex = show[(show["cohort"] == cohort) & show["model"].str.startswith("expert")]
        table("Patient total vs mean(E1, E2) — PRIMARY", ai[(ai.level == "patient") & (ai.reference == "E12")], kappa=True)
        table("Photo level vs mean(E1, E2)", ai[(ai.level == "photo") & (ai.reference == "E12")])
        if cohort == "all":
            L.extend(["### Region ICC(2,1) vs mean(E1, E2)", "", "| Model | Run | HN | Trunk | Arm | Leg | Total |", "|---|---|---|---|---|---|---|"])
            rg = ai[ai.reference == "E12"]
            for (m, r), g in rg.groupby(["model", "run"], sort=False):
                g = g.set_index("region")
                L.append(f"| {m} | {r} | " + " | ".join(fmt(g.loc[x, "ICC2_1"]) if x in g.index else "" for x in REGIONS) + " |")
            L.append("")
            table("Patient total vs mean(E1, E2, E3) — secondary", ai[(ai.level == "patient") & (ai.reference == "E123")], kappa=True)
            table("Patient total vs E3 alone — NOT independent for +SNUBH models", ai[(ai.level == "patient") & (ai.reference == "E3")], kappa=True)
            table("Patient total vs E1 / vs E2 alone", ai[(ai.level == "patient") & ai.reference.isin(["E1", "E2"])], kappa=True, show_ref=True)
            comp = ai[(ai.level == "component") & (ai.reference == "E12")]
            if len(comp):
                L.extend(["### Photo-level components vs mean(E1, E2): MAE (ICC)", "", "| Model | Run | Area score | " + " | ".join(SIGNS) + " |",
                          "|---|---|---|---|---|---|---|"])
                for (m, r), g in comp.groupby(["model", "run"], sort=False):
                    g = g.set_index("region")
                    L.append(f"| {m} | {r} | " + " | ".join(f"{fmt(g.loc[x, 'MAE'])} ({fmt(g.loc[x, 'ICC2_1'])})" for x in ["Area"] + SIGNS) + " |")
                L.append("")
        table("Expert reference (patient total; pairs and leave-one-out)", ex[ex.level == "patient"], kappa=True)
    if len(PS):
        L.extend(["## Pixel-level lesion segmentation (SNUBH whole photos)", "",
                  "Prediction = MC lesion probability ≥ 0.5, inside the skin mask. micro = pooled over pixels, macro = mean over photos. "
                  "FPF = false-positive fraction of non-lesional skin. holdout = 4 unseen SNUBH patient groups (82 photos); "
                  "selected = the 36 masked 20_ext test photos (full photos; site from the expert sheet).", "",
                  "| Model | Run | Split | Site | Photos | Dice micro | Dice macro | Precision | Recall | FPF | Soft Dice | GT frac | Pred frac |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
        for _, r in PS.iterrows():
            L.append(f"| {r['model']} | {r['run']} | {r['split']} | {r['site']} | {r['n_photos']} | {fmt(r['dice_micro'])} | {fmt(r['dice_macro'])} | "
                     f"{fmt(r['precision_micro'])} | {fmt(r['recall_micro'])} | {fmt(r['fp_fraction_micro'], 3)} | {fmt(r['soft_dice_micro'])} | "
                     f"{fmt(r['gt_frac_mean'])} | {fmt(r['pred_frac_mean'])} |")
        L.append("")
    L.extend(["## Files", "", "`wb_agreement.csv` (all metrics, long format), `wb_photo_values.csv`, `wb_patient_values.csv`, "
              "`wb_expert_photo_values.csv`, `wb_pixel_photo.csv`, `wb_pixel_summary.csv`.", ""])
    with open(f"{out}/REPORT_WB.md", "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
