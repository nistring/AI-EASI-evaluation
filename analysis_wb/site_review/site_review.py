"""Site review of whole-body lesion-segmentation errors (privacy-preserving silhouettes only; photos are never read).

Step 1 of 3: per-photo pixel statistics, silhouette images and contact sheets of the submitted and the proposed
whole-body model on the 82 held-out adult photographs and the 944 pediatric photographs -> runs/analysis/site_review/.
Photographs get anonymised IDs (A01…, C001…); the ID map `private_id_map.csv` stays local (never commit it).
Step 2: the sites visible in each silhouette were annotated by hand; the annotation file (anonymised photo ID ->
visible sites and error levels) is patient-level data and stays in runs/analysis/site_review/annotations.py.
Step 3: site_figure.py.

Colours: background white, TN skin light grey, TP green, FP red, FN blue. Predicted lesion = lesion_prob >= 0.5 inside
the skin mask (same framing as analysis_wb/wb_eval.skin_frame / pediatric_eval.skin_frame).
Run from the repo root (relative data/ and runs/ paths): python analysis_wb/site_review/site_review.py. CPU only.
"""
import glob
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUT = Path("runs/analysis/site_review")
SNUBH = "data/'20 Ext. (SNUBH-adult)"
CHILD = "data/'21 Ext. (SNUBH-child)"
ADULT = {"submitted": "runs/results/wb_paper_ref/0.0_whole_v0/20_ext_whole_holdout_last/maps",
         "revised": "runs/results/wb_hpunet_fixed_b1e-1_w1a_masks_teacher/seed0/20_ext_whole_holdout_last/maps"}
PED = {"submitted": "runs/results/pediatric/paper_0.0_whole_v0/21_ext_child_part{k}_last/maps",
       "revised": "runs/results/pediatric/wb_hpunet_fixed_b1e-1_w1a_masks_teacher/seed0/21_ext_child_part{k}_last/maps"}
COL = dict(bg=(255, 255, 255), tn=(205, 205, 205), tp=(0, 170, 0), fp=(230, 0, 0), fn=(0, 60, 255))
PANEL = 390  # px per panel side in the contact sheet
CACHE_SIDE = 1000  # cached category image max side


def skin_frame(root, stem, shape):
    m = cv2.imread(f"{root}/labels/skin_area/{stem}.png", 0)
    m = m * (m > 127)
    xs, ys = m.any(0).nonzero()[0], m.any(1).nonzero()[0]
    m = m[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    return cv2.threshold(cv2.resize(m, (shape[1], shape[0])), 127, 255, cv2.THRESH_BINARY)[1] > 0


def render(skin, pred, gt):
    img = np.full(skin.shape + (3,), 255, np.uint8)
    img[skin] = COL["tn"]
    img[pred & gt] = COL["tp"]
    img[pred & ~gt] = COL["fp"]
    img[~pred & gt] = COL["fn"]
    return img


def thin_mask(skin, frac=0.035):
    """Skin pixels removed by an opening with a disk of diameter frac * sqrt(skin area / pi)*2 -> thin protrusions."""
    r = max(3, int(frac * np.sqrt(skin.sum() / np.pi) * 2))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    op = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    return skin & ~op


def work(job):
    setname, stem, paths, root = job
    rows, imgs = [], {}
    skin = None
    for model, p in paths.items():
        z = np.load(p)
        prob = z["lesion_prob"].astype(np.float32)
        gt = z["gt_lesion"].astype(np.float32) >= 0.5
        if skin is None:
            skin = skin_frame(root, stem, prob.shape)
            thin = thin_mask(skin)
        pred = (prob >= 0.5) & skin
        gt = gt & skin
        tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        sk = int(skin.sum())
        rows.append(dict(set=setname, stem=stem, model=model, skin=sk, tp=tp, fp=fp, fn=fn, tn=sk - tp - fp - fn,
                         gt_px=int(gt.sum()), thin_px=int(thin.sum()), thin_fp=int((pred & ~gt & thin).sum()),
                         thin_nonles=int((thin & ~gt).sum())))
        img = render(skin, pred, gt)
        s = CACHE_SIDE / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        imgs[model] = img
    cdir = OUT / "cache" / setname
    cdir.mkdir(parents=True, exist_ok=True)
    for m, im in imgs.items():
        cv2.imwrite(str(cdir / f"{stem}__{m}.png"), im[..., ::-1])
    # thin-structure validation image (thin skin in purple over skin grey)
    tv = np.full(skin.shape + (3,), 255, np.uint8)
    tv[skin] = COL["tn"]
    tv[thin] = (150, 0, 200)
    s = CACHE_SIDE / max(tv.shape[:2])
    tv = cv2.resize(tv, (int(tv.shape[1] * s), int(tv.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else tv
    cv2.imwrite(str(cdir / f"{stem}__thin.png"), tv[..., ::-1])
    return rows


def fit(img, side):
    h, w = img.shape[:2]
    s = side / max(h, w)
    im = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - im.shape[0]) // 2, (side - im.shape[1]) // 2
    out[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    return out


def sheet(setname, items, stats, path, title, pairs_per_row=2, kind=("submitted", "revised")):
    """items: list of (stem, anon). stats: dict (stem, model) -> row."""
    lab_h = 34
    nrow = int(np.ceil(len(items) / pairs_per_row))
    W = pairs_per_row * 2 * PANEL + (pairs_per_row - 1) * 20
    H = 40 + nrow * (PANEL + lab_h + 8)
    can = np.full((H, W, 3), 255, np.uint8)
    cv2.putText(can, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    for i, (stem, anon) in enumerate(items):
        r, c = divmod(i, pairs_per_row)
        y = 40 + r * (PANEL + lab_h + 8)
        for j, m in enumerate(kind):
            x = c * (2 * PANEL + 20) + j * PANEL
            img = cv2.imread(str(OUT / "cache" / setname / f"{stem}__{m}.png"))[..., ::-1]
            can[y + lab_h:y + lab_h + PANEL, x:x + PANEL] = fit(img, PANEL)
            cv2.rectangle(can, (x, y + lab_h), (x + PANEL - 1, y + lab_h + PANEL - 1), (120, 120, 120), 1)
            if m in ("submitted", "revised"):
                st = stats[(stem, m)]
                fpf = st["fp"] / max(st["skin"] - st["gt_px"], 1)
                txt = f"{anon} {'SUB' if m == 'submitted' else 'REV'} FPF {fpf:.2f}"
            else:
                txt = f"{anon} thin-skin proxy"
            cv2.putText(can, txt, (x + 4, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(path), can[..., ::-1])


def main():
    os.chdir(Path(__file__).resolve().parents[2])
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, idmap = [], []
    a_stems = sorted(set.intersection(*[{Path(p).stem for p in glob.glob(d + "/*.npz")} for d in ADULT.values()]))
    assert len(a_stems) == 82, len(a_stems)
    for i, s in enumerate(a_stems):
        idmap.append(dict(set="adult", anon=f"A{i + 1:02d}", stem=s))
        jobs.append(("adult", s, {m: f"{d}/{s}.npz" for m, d in ADULT.items()}, SNUBH))
    p_files = {}
    for m, d in PED.items():
        for k in range(4):
            for f in glob.glob(d.format(k=k) + "/*.npz"):
                p_files.setdefault(Path(f).stem, {})[m] = f
    p_stems = sorted(s for s, v in p_files.items() if len(v) == 2)
    assert len(p_stems) == 944, len(p_stems)
    for i, s in enumerate(p_stems):
        idmap.append(dict(set="pediatric", anon=f"C{i + 1:03d}", stem=s))
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(len(p_stems), 80, replace=False).tolist())
    stats_file = OUT / "per_photo_stats_private.csv"
    if "--render-only" not in sys.argv:
        # metrics on ALL pediatric photos (for overall FPF); images cached for all too (cheap enough)
        for s in p_stems:
            jobs.append(("pediatric", s, p_files[s], CHILD))
        with Pool(24) as pool:
            rows = [r for rs in pool.imap_unordered(work, jobs, chunksize=4) for r in rs]
        pd.DataFrame(rows).to_csv(stats_file, index=False)
    pd.DataFrame(idmap).to_csv(OUT / "private_id_map.csv", index=False)
    os.chmod(OUT / "private_id_map.csv", 0o600)
    D = pd.read_csv(stats_file)
    anon = {(r.set, r.stem): r.anon for r in pd.DataFrame(idmap).itertuples()}
    D["anon"] = [anon[(a, b)] for a, b in zip(D.set, D.stem)]
    D["fpf"] = D.fp / (D.skin - D.gt_px).clip(lower=1)
    D["dice"] = 2 * D.tp / (2 * D.tp + D.fp + D.fn).clip(lower=1)
    D["fp_per_skin"] = D.fp / D.skin
    D.drop(columns=["stem"]).to_csv(OUT / "per_photo_stats_anon.csv", index=False)
    stats = {(r.stem, r.model): r._asdict() for r in D.itertuples()}
    # overall FPF
    lines = []
    for st in ("adult", "pediatric"):
        for m in ("submitted", "revised"):
            d = D[(D.set == st) & (D.model == m)]
            if st == "pediatric":
                ds = d[d.stem.isin([p_stems[i] for i in sample])]
            micro = d.fp.sum() / (d.skin.sum() - d.gt_px.sum())
            lines.append(dict(set=st, model=m, n=len(d), FPF_micro=micro, FPF_macro=d.fpf.mean(),
                              FNR_micro=d.fn.sum() / max(d.gt_px.sum(), 1),
                              Dice_micro=2 * d.tp.sum() / (2 * d.tp.sum() + d.fp.sum() + d.fn.sum()),
                              thin_skin_share=d.thin_px.sum() / d.skin.sum(),
                              thin_share_of_FP=d.thin_fp.sum() / max(d.fp.sum(), 1),
                              FPF_in_thin=d.thin_fp.sum() / max(d.thin_nonles.sum(), 1),
                              FPF_outside_thin=(d.fp.sum() - d.thin_fp.sum()) / max(d.skin.sum() - d.gt_px.sum() - d.thin_nonles.sum(), 1)))
    S = pd.DataFrame(lines)
    S.to_csv(OUT / "overall_fpf.csv", index=False)
    print(S.to_string())
    # sheets
    sd = OUT / "sheets"
    sd.mkdir(exist_ok=True)
    A = [(s, anon[("adult", s)]) for s in a_stems]
    for i in range(0, len(A), 8):
        sheet("adult", A[i:i + 8], stats, sd / f"adult_{i // 8 + 1:02d}.png",
              f"Adult holdout {A[i][1]}-{A[min(i + 7, len(A) - 1)][1]}  left=SUBMITTED right=REVISED(seed0)  green TP red FP blue FN")
    P = [(p_stems[j], anon[("pediatric", p_stems[j])]) for j in sample]
    for i in range(0, len(P), 8):
        sheet("pediatric", P[i:i + 8], stats, sd / f"ped_random_{i // 8 + 1:02d}.png",
              f"Pediatric random(seed0) {i + 1}-{min(i + 8, len(P))}  left=SUB right=REV(seed0)  green TP red FP blue FN")
    top = []
    for m in ("submitted", "revised"):
        d = D[(D.set == "pediatric") & (D.model == m)].sort_values("fp_per_skin", ascending=False).head(20)
        top += list(d.stem)
    top = sorted(set(top), key=lambda s: anon[("pediatric", s)])
    pd.DataFrame(dict(anon=[anon[("pediatric", s)] for s in top],
                      in_random=[s in {p_stems[j] for j in sample} for s in top],
                      top_sub=[s in set(D[(D.set == "pediatric") & (D.model == "submitted")].sort_values("fp_per_skin", ascending=False).head(20).stem) for s in top],
                      top_rev=[s in set(D[(D.set == "pediatric") & (D.model == "revised")].sort_values("fp_per_skin", ascending=False).head(20).stem) for s in top])
                 ).to_csv(OUT / "ped_topfp_list.csv", index=False)
    T = [(s, anon[("pediatric", s)]) for s in top]
    for i in range(0, len(T), 8):
        sheet("pediatric", T[i:i + 8], stats, sd / f"ped_topfp_{i // 8 + 1:02d}.png",
              f"Pediatric top-FP (union of top20/model) {i + 1}-{min(i + 8, len(T))}  left=SUB right=REV(seed0)")
    with open(OUT / "ped_random_sample.txt", "w") as f:
        f.write("\n".join(anon[("pediatric", p_stems[j])] for j in sample))


if __name__ == "__main__":
    main()
