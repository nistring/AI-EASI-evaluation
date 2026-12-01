"""Tables of the revision that the document builders read as CSV (whole-body pixel level, pediatric, VLM prompts,
foundation models, lesion threshold).

Reads ONLY existing analysis outputs under --analysis-root (default runs/analysis: wb_eval.py, two_stage_wb_eval.py,
pediatric_eval.py, foundation_seg_eval.py, thr_sens_table.py, paired_differences.py, final_tables.py) and the VLM
summary.json files under runs/vlm, and re-formats them with one set of model names and number formats. The only
recomputation is the trivial all-lesion-mask Dice reference for the ROI foundation-model table (from the stored rater
masks of the proposed model's map files). No patient-level values are written.

Writes <out> (default <analysis-root>/paper_tables): <id>.csv (numeric values) per table, TABLES.md (all tables +
cross-checks) and cross_checks.csv. Table ids: wb_pixel, pediatric, vlm_prompts, foundation_roi, foundation_wb,
lesion_threshold. CPU only; run from the repo root after the scripts above:

    python analysis/paper_tables.py [--analysis-root runs/analysis] [--out <analysis-root>/paper_tables] [--no-trivial]
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils import area2score  # noqa: E402

VLM = REPO / "runs" / "vlm"
MAPS = REPO / "runs" / "maps"
DS = [("Internal", "Int."), ("External", "Ext.")]

# ------------------------------------------------------------------------------------------------------------ names
# foundation_seg_eval.py comparator labels (roi_summary.csv / wb_summary.csv) -> display names (the CSVs keep the labels)
FOUND_NAMES = {
    "Proposed: ordinal HPU-Net": "Proposed",
    "Two-stage ResNet-50 soft, per-rater segmenters": "Two-stage (one segmenter per mask rater)",
    "paper WB model (v9)": "Paper WB model",
    "Proposed WB model (seed ensemble)": "Proposed (whole body)",
    "Two-stage WB-seg stage 1 (seed ensemble)": "Two-stage, WB-adapted seg. (stage 1)",
}
PROPOSED_ROI = "Revised ordinal HPU-Net"  # rows_final.csv method of the proposed ROI model

# whole body: labels of wb_eval.py (wb/), two_stage_wb_eval.py (two_stage_wb/) and pediatric_eval.py (pediatric/)
W1A = "wb_hpunet_fixed_b1e-1_w1a_masks_teacher_last"
PAPER_WB = "paper_ref_last (re-test, rule b)"
TS_PIX = "Two-stage WB-seg stage 1 (pixel maps)"
TS_PROPOSED = "HPU-Net corrected WB (proposed), rule b"
N_PROPOSED_WB = "Proposed (whole body)"
N_PAPER_WB = "Paper WB model"
N_TS_FAIR = "Two-stage (WB-adapted seg. + soft ResNet-50)"
PED = {
    N_PROPOSED_WB: "Corrected WB HPU-Net, proposed (rule b)",
    N_PAPER_WB: "Paper WB HPU-Net 0.0_whole v0 (rule b)",
    N_TS_FAIR: "Two-stage WB-seg + soft ResNet-50, lesion-weighted",
}
WB_NOTE = ("Proposed = the ordinal HPU-Net with the corrected implementation fine-tuned on whole-body data (SNUBH-adult "
           "lesion masks with teacher grades plus non-AD whole-body crops, 30 epochs, 3 seeds). Paper WB model = the "
           "submitted whole-body model re-tested with rule (b) and final-epoch weights. Two-stage = lesion segmenter "
           "fine-tuned on the same whole-body data + ROI-trained soft ResNet-50 classifier, lesion-weighted severity, "
           "revised colour pipeline as the proposed model.")


# -------------------------------------------------------------------------------------------------------- formatting
def fin(x):
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def f(x, d=2):
    if not fin(x):
        return "N/A"
    s = f"{float(x):.{d}f}"
    return s[1:] if re.fullmatch(r"-0\.0*", s) else s


def fci(x, lo, hi, d=2):
    return f(x, d) if not (fin(lo) and fin(hi)) else f"{f(x, d)} [{f(lo, d)}, {f(hi, d)}]"


def fsd(m, sd, d=2):
    return f(m, d) if not fin(sd) else f"{f(m, d)} ± {f(sd, d)}"


def one(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    if len(r) != 1:
        raise KeyError(f"expected 1 row for {kw}, got {len(r)}")
    return r.iloc[0]


# ------------------------------------------------------------------------------------------------------------ tables
class Table:
    def __init__(self, tid, title, cols, foot, sources):
        self.tid, self.title, self.cols, self.foot, self.sources = tid, title, cols, foot, sources
        self.rows, self.num = [], []

    def group(self, label):
        self.rows.append(("group", label))

    def add(self, cells, **num):
        assert len(cells) == len(self.cols), (self.tid, cells)
        self.rows.append(("row", [str(c) for c in cells]))
        self.num.append(num)

    def md(self):
        esc = lambda s: str(s).replace("|", "\\|")  # noqa: E731
        L = [f"### {self.tid}. {self.title}", "", "| " + " | ".join(esc(c) for c in self.cols) + " |",
             "|" + "|".join([":--"] + ["--:"] * (len(self.cols) - 1)) + "|"]
        for kind, x in self.rows:
            if kind == "group":
                L.append(f"| *{esc(x)}* |" + " |" * (len(self.cols) - 1))
            else:
                L.append("| " + " | ".join(esc(c) for c in x) + " |")
        L += ["", f"*Note.* {self.foot}" if self.foot else "", f"*Source:* {', '.join(f'`{s}`' for s in self.sources)}", ""]
        return "\n".join(L)

    def write(self, out):
        pd.DataFrame(self.num).to_csv(out / f"{self.tid}.csv", index=False)


# ------------------------------------------------------------------------------------------------------------- loads
def load(A):
    return {
        "roi": pd.read_csv(A / "final/rows_final.csv"),
        "wbpix": pd.read_csv(A / "wb/wb_pixel_summary.csv"),
        "tspix": pd.read_csv(A / "two_stage_wb/wb_pixel_summary.csv"),
        "fwb": pd.read_csv(A / "foundation_seg/wb_summary.csv"),
        "froi": pd.read_csv(A / "foundation_seg/roi_summary.csv"),
        "ped": pd.read_csv(A / "pediatric/pediatric_agreement.csv"),
        "pedpix": pd.read_csv(A / "pediatric/pediatric_pixel_summary.csv"),
        "thr": pd.read_csv(A / "thr_sens/thr_sens.csv"),
        "rule_c": pd.read_csv(A / "thr_sens/rule_c.csv"),
        "paired": pd.read_csv(A / "paired/paired_differences.csv"),
    }


# -------------------------------------------------------------------------------------------------------- whole body
def pix_seed_sd(df, model, split="holdout"):
    s = df[(df.model == model) & (df.split == split) & (df.site == "all") & df.run.str.fullmatch(r"seed\d+")]
    return s, s[["dice_micro", "dice_macro", "precision_micro", "recall_micro", "fp_fraction_micro", "pred_frac_mean"]].std(ddof=1)


def t_wb_pixel(D):
    t = Table("wb_pixel", "Whole body: lesion segmentation on the 82 held-out SNUBH-adult photos (inside the skin mask)",
              ["Model", "Runs", "Dice (micro)", "Dice (macro)", "Precision", "Recall", "FPF", "Pred. / GT lesion fraction",
               "Area-score MAE"],
              "82 photos of 4 SNUBH-adult patient groups not used in any training. Prediction = lesion probability ≥ 0.5 "
              "(HPU-Net: share of MC samples lesional; two-stage: blended stage-1 probability; foundation models: their own "
              "mask). Micro = pooled pixels, macro = mean over photos; FPF = false positives / non-lesional skin pixels. "
              "Foundation models are zero-shot with pre-registered primary prompts (SAM 3 'eczema', full photo; BiomedParse v1 "
              "'lesion', tiled); all prompts in table foundation_wb. Area-score MAE vs the GT mask's area score (ensemble rows "
              "only). " + WB_NOTE + " The two-stage stage 1 is the WB-adapted lesion segmenter of the two-stage pipeline.",
              ["runs/analysis/wb/wb_pixel_summary.csv", "runs/analysis/two_stage_wb/wb_pixel_summary.csv",
               "runs/analysis/foundation_seg/wb_summary.csv"])
    fwb = D["fwb"]

    def add(name, lab, r, sd=None, area=np.nan):
        g = lambda k, d=2: fsd(r[k], sd[k], d) if sd is not None else f(r[k], d)  # noqa: E731
        t.add([name, lab, g("dice_micro"), g("dice_macro"), g("precision_micro"), g("recall_micro"), g("fp_fraction_micro", 3),
               f"{f(r['pred_frac_mean' if 'pred_frac_mean' in r else 'pred_frac'])} / {f(r['gt_frac_mean' if 'gt_frac_mean' in r else 'gt_frac'])}",
               f(area)],
              model=name, runs=lab, **{k: r[k] for k in ["dice_micro", "dice_macro", "precision_micro", "recall_micro",
                                                          "fp_fraction_micro", "fp_fraction_macro"]},
              pred_frac=r.get("pred_frac_mean", r.get("pred_frac")), gt_frac=r.get("gt_frac_mean", r.get("gt_frac")),
              area_MAE=area, **({f"{k}_sd": v for k, v in sd.items()} if sd is not None else {}))

    def fcomp(label):
        return one(fwb, model=label, role="comparator")

    wp, tp = D["wbpix"], D["tspix"]
    t.group("Trained models")
    add(N_PROPOSED_WB, "3-seed ensemble", one(wp, model=W1A, run="ensemble", split="holdout", site="all"),
        area=fcomp("Proposed WB model (seed ensemble)").area_MAE)
    _, sd = pix_seed_sd(wp, W1A)
    add(N_PROPOSED_WB, "seed mean ± SD (n = 3)", one(wp, model=W1A, run="seed_mean", split="holdout", site="all"), sd=sd)
    add(N_PAPER_WB, "single run", one(wp, model=PAPER_WB, run="run", split="holdout", site="all"),
        area=fcomp("paper WB model (v9)").area_MAE)
    add("Two-stage, WB-adapted seg. (stage 1)", "3-seed ensemble",
        one(tp, model=TS_PIX, run="ensemble", split="holdout", site="all"),
        area=fcomp("Two-stage WB-seg stage 1 (seed ensemble)").area_MAE)
    _, sd = pix_seed_sd(tp, TS_PIX)
    add("Two-stage, WB-adapted seg. (stage 1)", "seed mean ± SD (n = 3)",
        one(tp, model=TS_PIX, run="seed_mean", split="holdout", site="all"), sd=sd)
    t.group("Zero-shot foundation models (primary prompt)")
    r = one(fwb, model="SAM 3", prompt="eczema", mode="full", variant="default")
    add("SAM 3 ('eczema')", "full photo", r, area=r.area_MAE)
    r = one(fwb, model="BiomedParse v1", prompt="lesion", mode="tiled", variant="default")
    add("BiomedParse v1 ('lesion')", "tiled", r, area=r.area_MAE)
    return t


# --------------------------------------------------------------------------------------------------------- pediatric
PED_ROWS = [  # (display name, runs label, pediatric_eval.py model label, run, is_seed_mean)
    (N_PROPOSED_WB, "3-seed ensemble", PED[N_PROPOSED_WB], "ensemble", False),
    (N_PROPOSED_WB, "seed mean ± SD (n = 3)", PED[N_PROPOSED_WB], "seed_mean", True),
    (N_PAPER_WB, "single run (rule b)", PED[N_PAPER_WB], "run", False),
    (N_TS_FAIR, "3-seed ensemble", PED[N_TS_FAIR], "ensemble", False),
]


def t_pediatric(D):
    P, PX = D["ped"], D["pedpix"]
    t = Table("pediatric", "Pediatric external validation (SNUBH-child, 944 photos / 105 patients): composite EASI and lesion segmentation",
              ["Model", "Runs", "Photo ρ [95% CI]", "Photo MAE", "Photo bias", "Photo ICC [95% CI]", "Patient ρ [95% CI]",
               "Patient MAE", "Patient bias", "Patient ICC [95% CI]", "Dice (micro)", "FPF"],
              "Single-rater ground truth (grades) plus lesion/skin masks; GT EASI = area score of the mask lesion fraction × Σ "
              "grades. Spearman ρ is primary; MAE/bias/ICC are secondary because the rater scores on a higher scale than E1/E2. "
              "Patient = mean over the patient's photos. ρ CIs: patient-cluster bootstrap. Dice/FPF inside the skin mask "
              "(probability ≥ 0.5). Test-only cohort: no model saw it in training or selection. " + WB_NOTE,
              ["runs/analysis/pediatric/pediatric_agreement.csv", "runs/analysis/pediatric/pediatric_pixel_summary.csv",
               "runs/analysis/pediatric/REPORT.md"])
    for name, lab, model, run, sm in PED_ROWS:
        cells, num = [name, lab], {"model": name, "runs": lab, "source_model": model, "run": run}
        for lev in ["photo", "patient"]:
            r = one(P, model=model, run=run, level=lev, component="EASI")
            if sm:
                cells += [fsd(r.spearman_rho, r.spearman_rho_sd), fsd(r.MAE, r.MAE_sd), fsd(r.bias, r.bias_sd), fsd(r.ICC2_1, r.ICC2_1_sd)]
            else:
                cells += [fci(r.spearman_rho, r.rho_lo, r.rho_hi), f(r.MAE), f(r.bias), fci(r.ICC2_1, r.ICC_lo, r.ICC_hi)]
            num.update({f"{lev}_{k}": r[k] for k in ["n", "spearman_rho", "rho_lo", "rho_hi", "spearman_rho_sd", "MAE", "MAE_sd",
                                                     "bias", "ICC2_1", "ICC_lo", "ICC_hi", "ICC2_1_sd", "mean_ai", "mean_ref"]})
        px = one(PX, model=model, run=run)
        if sm:
            seeds = PX[(PX.model == model) & PX.run.str.fullmatch(r"seed\d+")]
            cells += [fsd(px.dice_micro, seeds.dice_micro.std(ddof=1)), fsd(px.fp_fraction_micro, seeds.fp_fraction_micro.std(ddof=1), 3)]
        else:
            cells += [f(px.dice_micro), f(px.fp_fraction_micro, 3)]
        num.update(dice_micro=px.dice_micro, fp_fraction_micro=px.fp_fraction_micro, pred_frac=px.pred_frac_mean, gt_frac=px.gt_frac_mean)
        t.add(cells, **num)
    return t


# --------------------------------------------------------------------------------------------------------------- VLM
def t_vlm_prompts(D):
    t = Table("vlm_prompts", "VLM prompt sensitivity: Qwen3-VL-8B, few-shot, on the ROI test sets",
              ["Prompt", "Dataset", "n", "Composite MAE", "Composite Spearman ρ", "Area-score MAE", "ρ(SD)", "Invalid rate",
               "Non-compliance rate"],
              "Main = the study's rubric prompt; official = official HOME/EASI guidance wording; describe-then-score = the "
              "model first describes the lesion, then scores. 4 training-split shots, 1 greedy + 10 sampled answers; metrics "
              "use the 10 samples. Composite ρ = Spearman of the mean predicted EASI vs the 10-annotation mean; ρ(SD) = "
              "Spearman correlation between the SD of the sampled totals and the SD of the 10 annotated totals. "
              "Invalid = unparseable answers (NaN).",
              ["runs/vlm/Qwen3-VL-8B-Instruct_few_{19_int,19_ext}{,_official,_reason}/summary.json"])
    for tag, lab in [("", "Main prompt"), ("_official", "Official HOME/EASI wording"), ("_reason", "Describe-then-score")]:
        for ds, dl in [("19_int", "Internal"), ("19_ext", "External")]:
            p = VLM / f"Qwen3-VL-8B-Instruct_few_{ds}{tag}" / "summary.json"
            s = json.loads(p.read_text())
            assert s["config"].get("limit") is None, p
            c, comp = s["composite_sampled"], s["compliance"]
            row = dict(prompt=lab, dataset=dl, n=s["n_images"], composite_mae=c["composite_easi_mae"],
                       composite_spearman=c["composite_easi_spearman"], area_mae=c["area_score_mae_vs_mask_mean"],
                       rho_sd=s["uncertainty_spearman_sd"]["composite_easi_sd_vs_gt_combo_sd"],
                       invalid_rate=comp["invalid_rate_samples(NaN)"], noncompliance_rate=comp["noncompliance_rate_samples"])
            t.add([lab, dl, row["n"], f(row["composite_mae"]), f(row["composite_spearman"]), f(row["area_mae"]), f(row["rho_sd"]),
                   f(row["invalid_rate"], 3), f(row["noncompliance_rate"], 3)], **row)
    return t


# ------------------------------------------------------------------------------------------------- foundation models
def trivial_reference(datasets=("19_int", "19_ext")):
    """Dice vs the union of the 2 rater masks, and area-score error, of a prediction that marks every pixel lesional."""
    out = {}
    for ds in datasets:
        files = sorted((MAPS / "screen_hpunet_fixed_pre_color_b1e-1" / ds / "maps").glob("*.npz"))  # rater masks only
        dice, U, N, err = [], 0, 0, []
        for fp in files:
            with np.load(fp) as z:
                m = z["masks"].astype(bool)
            u = (m[0] | m[1])
            n, s = u.size, int(u.sum())
            dice.append(2 * s / (n + s))
            U, N = U + s, N + n
            gt = np.mean([float(area2score(np.array([x.mean()]))[0]) for x in m])
            err.append(float(area2score(np.array([1.0]))[0]) - gt)
        err = np.array(err)
        out[ds] = dict(n=len(files), dice_union=float(np.mean(dice)), dice_union_micro=2 * U / (N + U),
                       area_MAE=float(np.abs(err).mean()), area_bias=float(err.mean()))
    return out


def t_foundation(D, trivial):
    fr = D["froi"]
    ta = Table("foundation_roi", "Zero-shot segmentation foundation models on the ROI test sets: lesion mask and area score",
               ["Dataset", "Model", "Prompt", "Variant", "Role", "Dice ∪ (macro)", "Dice ∪ (micro)", "Area-score MAE",
                "Area-score bias", "Empty predictions"],
               "Dice against the union of the 2 rater masks in the 256 × 256 frame; area score = area2score of the predicted "
               "lesion fraction vs the mean of the 2 raters' area scores. Comparators: the proposed ROI model and the two-stage "
               "pipeline with one lesion segmenter per mask rater (lesion probability ≥ 0.5 of the pooled maps). References: an "
               "all-lesion mask (every pixel lesional; most ROIs are mostly lesional) and the rater-vs-rater Dice (M1 vs M2). "
               "Primary prompts were pre-registered; semantic-head / existence-gated variants and other prompts are sensitivity "
               "or exploratory analyses."
               + ("" if trivial else " The all-lesion reference was not recomputed in this run (--no-trivial)."),
               ["runs/analysis/foundation_seg/roi_summary.csv", "runs/maps/screen_hpunet_fixed_pre_color_b1e-1/{19_int,19_ext}/maps (rater masks)"])
    for ds, dl in [("19_int", "Internal"), ("19_ext", "External")]:
        ta.group(dl)
        sub = fr[fr.dataset == ds]
        for _, r in sub.iterrows():
            ta.add([dl, FOUND_NAMES.get(r.model, r.model), r.prompt, r.variant, r.role, f(r.dice_union),
                    f(r.dice_union_micro), f(r.area_MAE), f(r.area_bias), f(r.empty_pred)],
                   **{k: r[k] for k in ["dataset", "model", "prompt", "variant", "role", "n", "dice_union", "dice_union_micro",
                                        "area_MAE", "area_bias", "empty_pred", "rater_dice"]})
        if trivial and ds in trivial:
            x = trivial[ds]
            ta.add([dl, "Reference: all-lesion mask", "-", "-", "reference", f(x["dice_union"], 3), f(x["dice_union_micro"], 3),
                    f(x["area_MAE"]), f(x["area_bias"]), "0.00"], dataset=ds, model="all-lesion mask", role="reference", **x)
        rd = sub.rater_dice.dropna().unique()
        assert len(rd) == 1
        ta.add([dl, "Reference: rater M1 vs M2", "-", "-", "reference", f(rd[0]), "N/A", "N/A", "N/A", "N/A"],
               dataset=ds, model="rater M1 vs M2", role="reference", dice_union=rd[0])
    tb = Table("foundation_wb", "Zero-shot segmentation foundation models on the 82 held-out whole-body photos: all prompts",
               ["Model", "Prompt", "Mode", "Variant", "Role", "Dice (micro)", "Precision", "Recall", "FPF", "Pred. / GT fraction",
                "Area-score MAE"],
               "Inside the skin mask; FPF = false positives / non-lesional skin pixels. Primary: SAM 3 'eczema' (full photo), "
               "BiomedParse v1 'lesion' (tiled). Comparator rows are the trained models of table wb_pixel. Prompts other than "
               "the primary ones are sensitivity analyses; semantic-head variants are exploratory.",
               ["runs/analysis/foundation_seg/wb_summary.csv"])
    for _, r in D["fwb"].iterrows():
        tb.add([FOUND_NAMES.get(r.model, r.model), r.prompt, r["mode"], r.variant, r.role, f(r.dice_micro), f(r.precision_micro), f(r.recall_micro),
                f(r.fp_fraction_micro, 3), f"{f(r.pred_frac)} / {f(r.gt_frac)}", f(r.area_MAE)],
               **{k: r[k] for k in ["model", "prompt", "mode", "variant", "role", "n_photos", "dice_micro", "dice_macro",
                                    "precision_micro", "recall_micro", "fp_fraction_micro", "pred_frac", "gt_frac", "area_MAE", "area_bias"]})
    return [ta, tb]


# -------------------------------------------------------------------------------------------------- lesion threshold
def t_lesion_threshold(D):
    T, C = D["thr"], D["rule_c"]
    t = Table("lesion_threshold", "Lesion-threshold and severity-rule sensitivity of the proposed ROI model (3 seeds pooled, final epoch)",
              ["Dataset", "Variant", "Composite MAE [95% CI]", "Composite bias", "Area-score MAE", "Area-score bias",
               "ρ(SD) [95% CI]", "Coverage"],
              "A pixel is lesional when the sum of its 4 predicted sign grades is ≥ the threshold; 2 is pre-specified (unchanged "
              "from the submission) and reproduces the proposed model's row of the main ROI table (rows_final.csv), 1 and 3 are "
              "sensitivity analyses (GPU re-tests of the same final-epoch "
              "checkpoints, rule b). Rule (c) = rule (b) with severities rounded to 0.5 and the clinical integer area bins for AI "
              "and ground truth (derived from the stored rule-(b) samples; the derivation reproduces a GPU rule-(c) re-test "
              "exactly), threshold 2. Metrics and 2,000 image-bootstrap resamples as in analysis/final_tables.py.",
              ["runs/analysis/thr_sens/thr_sens.csv", "runs/analysis/thr_sens/rule_c.csv", "runs/analysis/thr_sens/REPORT.md"])
    keys = ["n_images", "K", "composite_MAE", "composite_MAE_ci_lo", "composite_MAE_ci_hi", "composite_bias", "area_MAE", "area_bias",
            "rho", "rho_ci_lo", "rho_ci_hi", "coverage"]

    def cells(r, lab):
        return [r.dataset, lab, fci(r.composite_MAE, r.composite_MAE_ci_lo, r.composite_MAE_ci_hi), f(r.composite_bias),
                f(r.area_MAE), f(r.area_bias), fci(r.rho, r.rho_ci_lo, r.rho_ci_hi), f(r.coverage)]
    for ds, _ in DS:
        t.group(ds)
        for r in T[T.dataset == ds].itertuples():
            lab = f"threshold ≥{r.threshold}" + (" (main, rule b)" if r.main else ", rule b")
            t.add(cells(r, lab), dataset=ds, variant=lab, **{k: getattr(r, k) for k in keys})
        r = one(C, dataset=ds, rule="rule (c), derived")
        t.add(cells(r, "rule (c), threshold ≥2"), dataset=ds, variant="rule (c)", **{k: getattr(r, k) for k in keys})
    return t


# ------------------------------------------------------------------------------------------------------ cross-checks
def cross_checks(D):
    """Agreement between overlapping sources (two computed values each; no expected values are stored in the code)."""
    R, P, PX, fwb = D["roi"], D["ped"], D["pedpix"], D["fwb"]
    C = []

    def same(label, a, b, d=4):
        ok = fin(a) and fin(b) and abs(float(a) - float(b)) < 10 ** -d
        C.append((label, f(a, d), f(b, d), "OK" if ok else "MISMATCH"))

    wb_ens = one(D["wbpix"], model=W1A, run="ensemble", split="holdout", site="all")
    ts_ens = one(D["tspix"], model=TS_PIX, run="ensemble", split="holdout", site="all")
    for k in ["dice_micro", "fp_fraction_micro", "pred_frac_mean"]:
        same(f"Proposed WB holdout {k}: wb/ vs two_stage_wb/", wb_ens[k],
             one(D["tspix"], model=TS_PROPOSED, run="ensemble", split="holdout", site="all")[k])
    pd_ = D["paired"]  # paired_differences.csv: whole-body and pediatric rows (proposed vs two-stage)
    x = one(pd_, setting="Whole-body held-out photos", metric="lesion Dice (pixels, micro)")
    same("paired_differences: whole-body proposed Dice vs wb_eval", x.proposed, wb_ens.dice_micro)
    same("paired_differences: whole-body two-stage Dice vs two_stage_wb_eval", x.two_stage, ts_ens.dice_micro)
    x = pd_[pd_.setting == "Pediatric external set"].set_index("metric")
    for m, col in [(N_PROPOSED_WB, "proposed"), (N_TS_FAIR, "two_stage")]:
        same(f"paired_differences: pediatric photo ρ vs pediatric_eval, {m}", x.loc["photo-level Spearman ρ (AI-EASI vs rater)", col],
             one(P, model=PED[m], run="ensemble", level="photo", component="EASI").spearman_rho)
        same(f"paired_differences: pediatric Dice vs pediatric_eval, {m}", x.loc["lesion Dice (pixels, micro)", col],
             one(PX, model=PED[m], run="ensemble").dice_micro)
    for ds, _ in DS:  # threshold 2 of the threshold table = the proposed model's rows_final.csv row (same runs, same resamples)
        x, r = one(D["thr"], dataset=ds, threshold=2), one(R, method=PROPOSED_ROI, kind="pooled", dataset=ds)
        for a, b in [("composite_MAE", "Total"), ("composite_MAE_ci_lo", "Total_ci_lo"), ("composite_MAE_ci_hi", "Total_ci_hi"),
                     ("rho", "rho"), ("coverage", "coverage")]:
            same(f"lesion_threshold: threshold 2 {a} vs rows_final.csv, {ds}", x[a], r[b])
    for fl, model, df in [("Proposed WB model (seed ensemble)", W1A, D["wbpix"]), ("paper WB model (v9)", PAPER_WB, D["wbpix"]),
                          ("Two-stage WB-seg stage 1 (seed ensemble)", TS_PIX, D["tspix"])]:
        run = "run" if model == PAPER_WB else "ensemble"
        same(f"WB Dice foundation_seg vs wb_eval, {fl}", one(fwb, model=fl, role="comparator").dice_micro,
             one(df, model=model, run=run, split="holdout", site="all").dice_micro)
    for ds, dl in [("19_int", "Internal"), ("19_ext", "External")]:
        s = json.loads((VLM / f"Qwen3-VL-8B-Instruct_few_{ds}" / "summary.json").read_text())
        same(f"Qwen3-VL few-shot MAE summary.json vs rows_final, {ds}", s["composite_sampled"]["composite_easi_mae"],
             one(R, method="Qwen3-VL-8B (few-shot)", kind="vlm", dataset=dl).Total)
    return C


# -------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--analysis-root", default=str(REPO / "runs" / "analysis"),
                    help="folder with the inputs: final/rows_final.csv, wb/, two_stage_wb/, pediatric/, foundation_seg/, thr_sens/, paired/")
    ap.add_argument("--out", default=None, help="default: <analysis-root>/paper_tables")
    ap.add_argument("--no-trivial", action="store_true", help="skip the all-lesion-mask Dice reference (reads the ROI rater masks)")
    args = ap.parse_args()
    root = Path(args.analysis_root)
    out = Path(args.out) if args.out else root / "paper_tables"
    out.mkdir(parents=True, exist_ok=True)
    D = load(root)
    trivial = None if args.no_trivial else trivial_reference()

    tables = [t_wb_pixel(D), t_pediatric(D), t_vlm_prompts(D)] + t_foundation(D, trivial) + [t_lesion_threshold(D)]
    C = cross_checks(D)
    for t in tables:
        t.write(out)
    pd.DataFrame(C, columns=["check", "value", "other_source", "status"]).to_csv(out / "cross_checks.csv", index=False)

    L = ["# Results tables for the revision (" + ", ".join(t.tid for t in tables) + ")", "",
         f"Generated by `analysis/paper_tables.py` on {datetime.datetime.now():%Y-%m-%d %H:%M}. The script only re-formats "
         "existing outputs under `runs/analysis/` and `runs/vlm/` (sources under each table); every table also exists as "
         "`<id>.csv` (numeric values) in this directory.", "",
         "Conventions: final-epoch weights and severity rule (b) throughout. Whole body: the proposed model (corrected HPU-Net "
         "fine-tuned on whole-body data; 3-seed ensemble primary, seed mean ± SD secondary), the submitted whole-body model "
         "(rule b re-test) and the two-stage comparator with the revised colour pipeline. Every ensemble row uses seeds 0-2 "
         "(K = 3). Pediatric: single-rater GT, correlation primary. 2 decimals for MAE / ICC / ρ / Dice, 3 for FPF. No "
         "patient-level values are included.", "",
         "## Tables", ""]
    L += [t.md() for t in tables]
    L += ["## Cross-checks", "", "Agreement between overlapping sources (two computed values each).", "",
          "| Check | Value | Other source | Status |", "|:--|--:|--:|:--|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in C]
    (out / "TABLES.md").write_text("\n".join(L) + "\n")
    bad = [c for c in C if c[3] != "OK"]
    print(f"wrote {len(tables)} tables to {out}; cross-checks: {len(C) - len(bad)} OK, {len(bad)} mismatch")
    for c in bad:
        print("  MISMATCH:", c)


if __name__ == "__main__":
    main()
