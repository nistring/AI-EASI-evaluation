"""Paired comparisons, proposed model minus two-stage pipeline (bootstrap 95 % CIs). CPU only; reads saved outputs.

  ROI:        MAE of the image-level score, proposed (3 seeds pooled) minus the two-stage pipeline with one segmenter per
              rater (ResNet-50 and ViT-S/16 classifiers, 3 seeds pooled), 2,000-image bootstrap.
  Pediatric:  image- and patient-level Spearman rho and lesion Dice, patient-cluster bootstrap.
  Whole body: lesion Dice on the 82 held-out photographs, photo bootstrap.
The pediatric and whole-body parts compare the proposed whole-body model with the whole-body two-stage pipeline (labels of
analysis_wb/pediatric_eval.py and analysis_wb/two_stage_wb_eval.py) and are skipped while those outputs are missing.

Output (--out, default runs/analysis/paired): paired_differences.csv.

    python analysis/paired_differences.py [--ped-model LABEL] [--wb-model LABEL]
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
R = REPO / "runs"
B = 2000
SEED = 20261126
DS = {"19_int": "Internal", "19_ext": "External"}
PROPOSED = "screen_hpunet_fixed_pre_color_b1e-1"  # run folder of the proposed ROI model (configs/roi_hpunet.yaml)
TWO_STAGE = {"ResNet-50": "maps/two_stage_rater_resnet50_soft_last/{ds}/results_pooled.pkl",
             "ViT-S/16": "maps/two_stage_rater_vit_s16_soft_last/{ds}/results_pooled.pkl"}
# whole-body / pediatric labels of two_stage_wb_eval.py / pediatric_eval.py
WB_MODEL = "HPU-Net corrected WB (proposed), rule b"
PED_MODEL = "Corrected WB HPU-Net, proposed (rule b)"
TS_PED = "Two-stage WB-seg + soft ResNet-50, lesion-weighted"
TS_WB = "Two-stage WB-seg stage 1 (pixel maps)"


def load(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def roi(rng, classifier):
    """ROI test sets: MAE difference against the two-stage pipeline with this classifier."""
    res = []
    for ds, dn in DS.items():
        rs = [load(p) for p in sorted(R.glob(f"results/{PROPOSED}/seed*/{ds}_last/results.pkl"))]
        assert len(rs) == 3, f"{PROPOSED}: expected 3 seeds, found {len(rs)}"
        names = list(rs[0]["file_names"])
        for r in rs[1:]:
            assert list(r["file_names"]) == names
        p = np.concatenate([np.asarray(r["easi"]).sum(-1) for r in rs], 1).mean(1)
        g = np.asarray(rs[0]["gt_easi"]).sum(-1).mean(1)
        t = load(R / TWO_STAGE[classifier].format(ds=ds))
        tn = list(t["file_names"])
        idx = [tn.index(f) for f in names]
        q = np.asarray(t["easi"]).sum(-1).mean(1)[idx]
        assert np.allclose(np.asarray(t["gt_easi"]).sum(-1).mean(1)[idx], g)
        d = np.abs(p - g) - np.abs(q - g)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        res.append(dict(setting=f"ROI {dn.lower()} test set", n=f"{len(d)} images", metric=f"MAE, two-stage {classifier}",
                        proposed=np.abs(p - g).mean(), two_stage=np.abs(q - g).mean(), diff=d.mean(),
                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), better="lower"))
    return res


def dice(d, ii):
    s = d.iloc[ii][["tp", "fp", "fn"]].sum()
    return 2 * s.tp / (2 * s.tp + s.fp + s.fn)


def pediatric(rng, W):
    """Pediatric external set, patient-cluster bootstrap: proposed WB model W vs the WB-adapted two-stage."""
    pv = pd.read_csv(R / "analysis/pediatric/pediatric_photo_values.csv")
    px = pd.read_csv(R / "analysis/pediatric/pediatric_pixel_photo.csv")

    def ens(model):
        d = pv[pv.model == model]
        return d.groupby("photo_idx").agg(AI=("AI_EASI", "mean"), GT=("GT_EASI", "first"), patient=("patient", "first"))

    def rho(a, b):
        return spearmanr(a, b).statistic

    def patient_level(df, ii):
        agg = df.iloc[ii].groupby("patient")[["AI", "GT"]].mean()
        return rho(agg.AI, agg.GT)

    def pix(model):
        return px[(px.model == model) & (px.run == "ensemble")].set_index("photo").sort_index()

    w, tt = ens(W), ens(TS_PED)
    assert (w.index == tt.index).all() and np.allclose(w.GT, tt.GT)
    pats = w.patient.unique()
    by_pat = {pt: np.flatnonzero(w.patient.values == pt) for pt in pats}
    alli = np.arange(len(w))
    pw, pt_ = pix(W), pix(TS_PED)
    assert (pw.index == pt_.index).all()
    point = dict(photo=(rho(w.AI, w.GT), rho(tt.AI, tt.GT)), patient=(patient_level(w, alli), patient_level(tt, alli)),
                 dice=(dice(pw, alli), dice(pt_, alli)))
    boot = {k: [] for k in point}
    for _ in range(B):
        ii = np.concatenate([by_pat[x] for x in rng.choice(pats, len(pats))])
        boot["photo"].append(rho(w.AI.values[ii], w.GT.values[ii]) - rho(tt.AI.values[ii], tt.GT.values[ii]))
        boot["patient"].append(patient_level(w, ii) - patient_level(tt, ii))
        boot["dice"].append(dice(pw, ii) - dice(pt_, ii))
    res = []
    for k, lab in [("photo", "photo-level Spearman ρ (AI-EASI vs rater)"), ("patient", "patient-level Spearman ρ"),
                   ("dice", "lesion Dice (pixels, micro)")]:
        a, b = point[k]
        res.append(dict(setting="Pediatric external set", n=f"{len(w)} photos / {len(pats)} children", metric=lab, proposed=a,
                        two_stage=b, diff=a - b, lo=np.percentile(boot[k], 2.5), hi=np.percentile(boot[k], 97.5), better="higher"))
    return res


def whole_body(rng, M):
    """Whole-body held-out photos: lesion Dice, photo bootstrap (4 patient groups -> descriptive)."""
    wp = pd.read_csv(R / "analysis/two_stage_wb/wb_pixel_photo.csv")
    wp = wp[wp.split == "holdout"]
    a = wp[(wp.model == M) & (wp.run == "ensemble")].set_index("photo").sort_index()
    b = wp[(wp.model == TS_WB) & (wp.run == "ensemble")].set_index("photo").sort_index()
    assert len(a) == 82 and (a.index == b.index).all(), (len(a), len(b))
    alli = np.arange(len(a))
    da, db = dice(a, alli), dice(b, alli)
    bs = [dice(a, ii) - dice(b, ii) for ii in (rng.integers(0, len(a), len(a)) for _ in range(B))]
    return [dict(setting="Whole-body held-out photos", n=f"{len(a)} photos (4 patient groups)", metric="lesion Dice (pixels, micro)",
                 proposed=da, two_stage=db, diff=da - db, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), better="higher")]


def has_model(csv, col, label):
    f = R / csv
    return label is not None and f.exists() and (pd.read_csv(f, usecols=[col])[col] == label).any()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(R / "analysis/paired"))
    ap.add_argument("--ped-model", default=PED_MODEL, help="pediatric_photo_values.csv label of the proposed WB model")
    ap.add_argument("--wb-model", default=WB_MODEL, help="two_stage_wb/wb_pixel_photo.csv label of the proposed WB model")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = roi(rng, "ResNet-50")
    if has_model("analysis/pediatric/pediatric_photo_values.csv", "model", args.ped_model):
        rows += pediatric(rng, args.ped_model)
    else:
        print(f"[paired_differences] pediatric part skipped: {args.ped_model!r} not found")
    if has_model("analysis/two_stage_wb/wb_pixel_photo.csv", "model", args.wb_model):
        rows += whole_body(rng, args.wb_model)
    else:
        print(f"[paired_differences] whole-body part skipped: {args.wb_model!r} not found")
    rows += roi(np.random.default_rng(SEED), "ViT-S/16")  # same image resamples as the ResNet-50 comparison
    pd.DataFrame(rows).to_csv(out / "paired_differences.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
