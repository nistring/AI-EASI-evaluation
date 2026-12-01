"""Whole-body example figure (Fig. 5 of the revised manuscript) on the held-out SNUBH whole photos (82 photos, 4 held-out patient groups) with
GT lesion masks. Pixel maps come from main.py `test.save_maps` (`lesion_prob`, `grade_mean`, `gt_lesion`). CPU only.

## Models (final-epoch checkpoints, seed 0)

The proposed whole-body model and the whole-body two-stage segmenter (lesion only, no pixel grades) are drawn; the submitted
whole-body model (re-tested) takes part in the photo set and the metrics file but is hidden by default (`--hide`).

## Photo selection rule (documented, no cherry-picking)

The holdout photos have NO body-site metadata. The photo code P## does not map to a site consistently (see
`analysis_wb/wb_eval.py`), so site stratification is not possible.

1. Photos showing a face are excluded. They are detected by OpenCV Haar cascades (frontal + profile, run on the framed photo
   downscaled to ≤ 800 px). Excluded photos are counted in the report and never rendered.
2. Tertiles of the GT lesion fraction (lesion pixels / skin pixels).
3. In each tertile, pick the 2 photos closest to the tertile's median lesion fraction, from different patient groups
   (ties: anonymised photo ID order). This gives 6 photos. G1… are hospital-number groups; consecutive numbers of one
   patient are not merged here, so the 4 held-out patient groups appear as 5 G-labels.

## Anonymisation

File names contain hospital numbers. Photos are shown as WB01…, patient groups as G1…; the ID map is
`private_id_map.csv` in the output directory (runs/ is outside the git repository). No hospital number appears in figures,
reports or file names.

## Panels

- photo (inside the skin mask, WholeBodyTestDataset frame);
- GT lesion outline;
- per model, lesion probability as alpha × expected-grade colour (max over signs; green 1 – yellow 2 – red 3, as paper
  Fig. 2), with the GT outline in white.

Per photo the annotation gives Dice and the false-positive fraction (FPF), computed in the skin mask with predicted
lesion = lesion probability ≥ 0.5, via `wb_eval.pixel_counts` / `pixel_metrics`.

Usage: `python analysis/wb_qualitative.py --out runs/analysis/revision_figs [--exclude WBxx ...]`
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis_wb"))
sys.path.insert(0, str(REPO / "analysis"))
import wb_eval as W  # noqa: E402  (read-only import; chdirs to the repo root)
from qualitative_figures import grade_colour, legend, panel  # noqa: E402

MODELS = [
    ("paper WB model (v9)", "runs/results/wb_paper_ref/0.0_whole_v0/20_ext_whole_holdout_last/maps"),  # submitted model, re-tested
    ("Proposed\n(seed 0)", "runs/results/wb_hpunet_fixed_b1e-1_w1a_masks_teacher/seed0/20_ext_whole_holdout_last/maps"),
    ("Two-stage, WB-adapted seg\n(seed 0; lesion only, no pixel grades)", "runs/results/two_stage_color_wb/wbseg/seed0/20_ext_whole_holdout_last/maps"),
]
NO_GRADE_RGB = np.array([70, 130, 230], dtype=np.float32)  # lesion colour for models without per-pixel grades
SNUBH = "data/'20 Ext. (SNUBH-adult)"
MAXPX = 800


def frame(stem, shape):
    img = cv2.imread(f"{SNUBH}/whole/{stem}.jpg")
    m = cv2.imread(f"{SNUBH}/labels/skin_area/{stem}.png", 0)
    m = m * (m > 127)
    xs, ys = m.any(0).nonzero()[0], m.any(1).nonzero()[0]
    img = (img * (m > 0)[..., None])[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    img = cv2.resize(img, (shape[1], shape[0]))[..., ::-1]
    return np.ascontiguousarray(img)


def small(x, interp=cv2.INTER_AREA):
    h, w = x.shape[:2]
    s = MAXPX / max(h, w)
    return cv2.resize(x.astype(np.float32) if x.dtype == bool else x, (int(w * s), int(h * s)), interpolation=interp) if s < 1 else x


_CASC = [cv2.CascadeClassifier(cv2.data.haarcascades + f) for f in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml")]


def has_face(rgb):
    g = cv2.cvtColor(small(rgb), cv2.COLOR_RGB2GRAY)
    for c in _CASC:
        for img in (g, cv2.flip(g, 1)):
            if len(c.detectMultiScale(img, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))):
                return True
    return False


def contour(rgb, mask, col=(255, 255, 255), th=2):
    out = np.ascontiguousarray(rgb.copy())
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, col, th)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/analysis/revision_figs")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="anonymised photo IDs to drop (photos with a visible face that the detector missed); the rule picks the "
                         "next photo. The IDs used for the paper are kept with the local document build scripts")
    ap.add_argument("--name", default="Fig5_WB_examples")
    ap.add_argument("--hide", nargs="*", default=["paper WB model (v9)"],
                    help="model labels (first line) to leave out of the drawn columns; the photo set and the selection rule still "
                         "use every model, so the same photos (and anonymised IDs) are chosen")
    ap.add_argument("--pdf", action=argparse.BooleanOptionalAction, default=True, help="also write <name>.pdf")
    ap.add_argument("--concise", action=argparse.BooleanOptionalAction, default=True,
                    help="manuscript labels: short column headers (Input, Reference, Proposed, Two-stage), short row labels "
                         "(lesion-fraction tertile), Dice / FPF only, no photo IDs and no title; the explanations go in the caption")
    args = ap.parse_args()
    shown = [(lab, d) for lab, d in MODELS if lab.split("\n")[0] not in args.hide]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = sorted(set.intersection(*[{p.stem for p in Path(d).glob("*.npz")} for _, d in MODELS]))
    groups = sorted({s.split("_P")[0] for s in stems})
    gid = {g: f"G{i + 1}" for i, g in enumerate(groups)}
    pid = {s: f"WB{i + 1:02d}" for i, s in enumerate(stems)}
    pd.DataFrame([dict(anon_photo=pid[s], anon_group=gid[s.split("_P")[0]], file_stem=s) for s in stems]).to_csv(out / "private_id_map.csv", index=False)
    rows = []
    for s in stems:
        z = np.load(Path(MODELS[0][1]) / f"{s}.npz")
        gt = z["gt_lesion"].astype(np.float32) >= 0.5
        skin = W.skin_frame(s, gt.shape)
        rows.append(dict(stem=s, photo=pid[s], group=gid[s.split("_P")[0]], gt_frac=(gt & skin).sum() / skin.sum()))
    T = pd.DataFrame(rows)
    T["face"] = [has_face(frame(s, np.load(Path(MODELS[0][1]) / f"{s}.npz")["gt_lesion"].shape)) for s in T.stem]
    C = T[~T.face & ~T.photo.isin(args.exclude)].copy()
    C["tertile"] = pd.qcut(C.gt_frac.rank(method="first"), 3, labels=["low", "mid", "high"])
    pick = []
    for t in ["low", "mid", "high"]:
        c = C[C.tertile == t].copy()
        c["d"] = (c.gt_frac - c.gt_frac.median()).abs()
        used = set()
        for _, r in c.sort_values(["d", "photo"]).iterrows():
            if r.group not in used:
                pick.append(dict(r, tertile=t))
                used.add(r.group)
            if len(used) == 2:
                break
    P = pd.DataFrame(pick)
    metrics = []
    ncol = 2 + len(shown)
    fig, axes = plt.subplots(len(P), ncol, figsize=(2.3 * ncol, 2.5 * len(P) + 0.8), squeeze=False)
    for i, r in enumerate(P.itertuples()):
        z0 = np.load(Path(MODELS[0][1]) / f"{r.stem}.npz")
        gt = z0["gt_lesion"].astype(np.float32) >= 0.5
        skin = W.skin_frame(r.stem, gt.shape)
        img = frame(r.stem, gt.shape)
        gs = small(gt.astype(np.uint8), cv2.INTER_NEAREST) > 0
        im_s = small(img)
        if args.concise:
            panel(axes[i, 0], im_s, "Input" if i == 0 else None, None, 9)
            axes[i, 0].set_ylabel(f"{r.tertile.capitalize()}\nlesion fraction", fontsize=9.5)
            panel(axes[i, 1], contour(im_s, gs, (0, 255, 255)), "Reference" if i == 0 else None, f"{r.gt_frac:.2f}", 9)
        else:
            panel(axes[i, 0], im_s, "Photo (skin mask)" if i == 0 else None, f"{r.photo} ({r.group}), {r.tertile} lesion-fraction tertile", 8)
            panel(axes[i, 1], contour(im_s, gs, (0, 255, 255)), "GT lesion mask" if i == 0 else None, f"GT lesion fraction {r.gt_frac:.2f}", 8)
        for j, (lab, d) in enumerate(shown):
            z = np.load(Path(d) / f"{r.stem}.npz")
            lp = z["lesion_prob"].astype(np.float32)
            c = W.pixel_counts(lp, gt.astype(np.float32), skin)
            m = W.pixel_metrics(c)
            metrics.append(dict(photo=r.photo, model=lab.replace("\n", " "), dice=m["dice"], fp_fraction=m["fp_fraction"], pred_frac=c["pred_frac"], gt_frac=c["gt_frac"]))
            a = small(lp)[..., None]
            if "grade_mean" in z.files:
                col = grade_colour(small(z["grade_mean"].astype(np.float32).max(0)))
            else:  # e.g. two-stage: one grade per image, so the lesion is drawn in a single neutral colour
                col = np.broadcast_to(NO_GRADE_RGB, im_s.shape)
            ov = np.clip(im_s * (1 - a) + a * col, 0, 255).astype(np.uint8)
            head = (lab.split("\n")[0].split(",")[0] if args.concise else lab) if i == 0 else None
            panel(axes[i, 2 + j], contour(ov, gs), head, f"Dice {m['dice']:.2f}, FPF {m['fp_fraction']:.2f}", 9 if args.concise else 8)
    if not args.concise:
        fig.suptitle("Held-out SNUBH whole photos: lesion probability (alpha) × expected grade (max sign; green 1, yellow 2, red 3); "
                     "white = GT lesion outline", fontsize=9, x=0.01, ha="left")
    legend(fig, fs=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    for ext in ("png", "svg") + (("pdf",) if args.pdf else ()):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    M = pd.DataFrame(metrics)
    M.to_csv(out / "FigWB_photo_metrics.csv", index=False)
    L = ["# FigWB: whole-body qualitative figure (held-out SNUBH photos)\n", __doc__.split("Usage")[0],
         f"## Selection\n\n{len(T)} holdout photos; {int(T.face.sum())} excluded for a detected face; manually excluded: "
         f"{', '.join(args.exclude) or 'none'}; {len(C)} eligible.\n",
         "**Caveat:** the Haar detector misses faces whose eyes already carry the dataset's black eye bars. Head-and-neck photos can "
         "therefore be selected; in the SNUBH source they show the original black eye bars. Use `--exclude WBxx` to drop such photos "
         "(the rule then takes the next-closest photo) if a figure must not show any face.\n",
         P[["photo", "group", "tertile", "gt_frac"]].round(3).to_markdown(index=False),
         "\n## Per-photo pixel metrics\n", M.round(3).to_markdown(index=False),
         f"\nFiles: `{args.name}.png` / `.svg`, `FigWB_photo_metrics.csv`; the ID map is `private_id_map.csv` (local only).\n"]
    (out / "REPORT_WB.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[2:]))


if __name__ == "__main__":
    main()
