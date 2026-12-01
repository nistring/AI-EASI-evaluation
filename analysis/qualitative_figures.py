"""ROI example figures of the revision, rendered from the saved per-pixel maps
(runs/maps/<model>/<ds>/maps/<stem>.npz, scripts_rev/save_maps.py / two_stage_maps.py). CPU only.

  Fig2_ROI_examples    grade maps: input with the two raters' outlines, raters, proposed, two-stage, softmax ablation
  Fig3_entropy         per-pixel entropy of the grade distribution for the same images and columns
  FigS1_failure_cases  the three images with the largest error of the proposed model

Colour code (as the paper's Fig. 2, `utils.heatmap`): pixel = p0 · image + p1 · green + p2 · yellow + p3 · red, where p_k
is the share of samples (or of the 10 annotations = 2 masks × 5 graders) with grade k, averaged over the 4 signs. The
numbers under the panels are the image-level score, mean ± SD over the samples or over the 10 annotations (rule b, from
`results_pooled.pkl`). Entropy: of the same empirical grade distribution, averaged over the 4 signs (0 … log 4 nats).

Image selection (fixed rule): per test set, tertiles of rater disagreement (SD of the 10 annotated scores) and of severity
(their mean); in the cells (low disagreement, mild), (low disagreement, severe) and (high disagreement, moderate) the image
whose mean annotated score is closest to the cell median (ties: smaller file ID). Failure cases: the 3 images with the
largest |pooled score − mean annotated score| of the proposed model over both test sets.

Usage (from the repo root):
  python analysis/qualitative_figures.py --out runs/analysis/revision_figs
"""

import argparse
import pickle
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SITE = {"19_int": "Int. (SNU)", "19_ext": "Ext. (SNUBH)"}
MODELS = [  # column header, runs/maps/<dir> (3 seeds pooled, final epoch)
    ("Proposed", "screen_hpunet_fixed_pre_color_b1e-1"),
    ("Two-stage", "two_stage_rater_resnet50_soft_last"),  # one segmenter per rater
    ("Softmax ablation", "hpunet_fixed_b1e-1_softmax"),
]
GRADE_RGB = np.array([[127, 255, 0], [255, 255, 0], [255, 0, 0]], np.float32)  # grade 1 green, 2 yellow, 3 red (paper Fig. 2)
MAX_ENT = np.log(4)


def blend(img, dist):
    """img HxWx3 uint8 RGB; dist HxWx4 class distribution -> HxWx3 uint8 (utils.heatmap colour code)."""
    out = img.astype(np.float32) * dist[..., :1] + (dist[..., 1:, None] * GRADE_RGB).sum(-2)
    return np.clip(out, 0, 255).astype(np.uint8)


def read_img(ds, name):
    img = cv2.imread(f"data/'19/images/{SITE[ds]}/{name}")[..., ::-1]
    return cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)


def outline(img, masks):
    vis = np.ascontiguousarray(img.copy())
    for m, col in zip(masks, [(0, 255, 255), (255, 0, 255)]):  # RGB: cyan = mask rater 1, magenta = mask rater 2
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cs, -1, col, 1)
    return vis


def gt_dist(z):
    masks, grades = z["masks"].astype(bool), z["grades"].astype(int)  # 2HW, 5C
    maps = masks[:, None, None] * grades.T[None, :, :, None, None]  # 2 C 5 H W
    return np.stack([(maps == k).mean((0, 2)) for k in range(4)], -1)  # C H W 4


class Source:
    def __init__(self, label, d):
        self.label = label
        self.d = {ds: Path(f"runs/maps/{d}/{ds}") for ds in SITE}
        self.res = {}
        for ds, p in self.d.items():
            f = p / "results_pooled.pkl"
            if f.exists():
                r = pickle.load(open(f, "rb"))
                comp = np.asarray(r["easi"], float).sum(-1)
                self.res[ds] = pd.DataFrame(dict(ai_mean=comp.mean(1), ai_sd=comp.std(1)),
                                            index=[n.rsplit(".", 1)[0] for n in r["file_names"]])

    def npz(self, ds, stem):
        return np.load(self.d[ds] / "maps" / f"{stem}.npz")


def gt_table(src, ds):
    r = pickle.load(open(src.d[ds] / "results_pooled.pkl", "rb"))
    comp = np.asarray(r["gt_easi"], float).sum(-1)
    return pd.DataFrame(dict(gt_mean=comp.mean(1), gt_sd=comp.std(1)), index=[n.rsplit(".", 1)[0] for n in r["file_names"]])


def select_examples(gt):
    t = gt.copy()
    t["dis"] = pd.qcut(t.gt_sd.rank(method="first"), 3, labels=["low", "mid", "high"])
    t["sev"] = pd.qcut(t.gt_mean.rank(method="first"), 3, labels=["mild", "moderate", "severe"])
    picks = []
    for dis, sev in [("low", "mild"), ("low", "severe"), ("high", "moderate")]:
        c = t[(t.dis == dis) & (t.sev == sev)]
        med = c.gt_mean.median()
        c = c.assign(dist=(c.gt_mean - med).abs()).reset_index().sort_values(["dist", "index"])
        picks.append(dict(stem=c.iloc[0]["index"], cell=f"{dis} disagreement / {sev}", n_cell=len(c), cell_median=med))
    return picks


def panel(ax, img, title=None, text=None, fs=6):  # noqa: D103
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fs + 1)
    if text:
        ax.text(0.5, -0.04, text, transform=ax.transAxes, ha="center", va="top", fontsize=fs)


def legend(fig, y=0.005, fs=7):
    h = [Patch(color=np.array(c) / 255, label=f"grade {k + 1}") for k, c in enumerate(GRADE_RGB)]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, y))


def grade_entropy(dist):
    """dist C×H×W×4 grade distribution -> H×W entropy (nats) averaged over the C signs; 0 … log 4."""
    p = np.clip(dist, 1e-12, 1.0)
    return -(dist * np.log(p)).sum(-1).mean(0)


def summary_figure(rows, sources, gtt, out, name, fs=9, w=2.2, h=2.45, exts=("png", "svg", "pdf")):
    """rows: list of (ds, stem, row label). Columns: input, raters, one per source."""
    cols = 2 + len(sources)
    fig, axes = plt.subplots(len(rows), cols, figsize=(w * cols, h * len(rows) + 0.6), squeeze=False)
    for i, (ds, stem, lab) in enumerate(rows):
        z0 = sources[0].npz(ds, stem)
        img = read_img(ds, f"{stem}.jpg")
        g = gtt[ds].loc[stem]
        panel(axes[i, 0], outline(img, z0["masks"]), "Input" if i == 0 else None, None, fs)
        axes[i, 0].set_ylabel(f"{'Internal' if ds == '19_int' else 'External'}\n{lab}", fontsize=fs + 0.5)
        panel(axes[i, 1], blend(img, gt_dist(z0).mean(0)), "Raters" if i == 0 else None, f"{g.gt_mean:.1f} ± {g.gt_sd:.1f}", fs)
        for j, s in enumerate(sources):
            z = s.npz(ds, stem)
            dist = z["freq"].astype(np.float32) / 255.0
            dist = dist / np.clip(dist.sum(-1, keepdims=True), 1e-6, None)
            r = s.res[ds].loc[stem]
            panel(axes[i, 2 + j], blend(img, dist.mean(0)), s.label if i == 0 else None, f"{r.ai_mean:.1f} ± {r.ai_sd:.1f}", fs)
    legend(fig, fs=fs + 1)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    for ext in exts:
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def entropy_figure(rows, sources, out, name, fs=9, w=2.2, h=2.3, exts=("png", "svg", "pdf")):
    """Per-pixel entropy of the grade distribution (empirical, averaged over the four signs) of the ten annotations and of
    each model's samples, on the same rows as Fig. 2. Columns: input with the two raters' outlines, raters, one per source."""
    cols = 2 + len(sources)
    fig, axes = plt.subplots(len(rows), cols, figsize=(w * cols, h * len(rows) + 0.6), squeeze=False)
    im = None
    for i, (ds, stem, lab) in enumerate(rows):
        z0 = sources[0].npz(ds, stem)
        img = read_img(ds, f"{stem}.jpg")
        panel(axes[i, 0], outline(img, z0["masks"]), "Input" if i == 0 else None, None, fs)
        axes[i, 0].set_ylabel(f"{'Internal' if ds == '19_int' else 'External'}\n{lab}", fontsize=fs + 0.5)
        maps = [("Raters", grade_entropy(gt_dist(z0)))]
        for s in sources:
            d = s.npz(ds, stem)["freq"].astype(np.float32) / 255.0
            maps.append((s.label, grade_entropy(d / np.clip(d.sum(-1, keepdims=True), 1e-6, None))))
        for k, (head, e) in enumerate(maps):
            ax = axes[i, 1 + k]
            panel(ax, e, head if i == 0 else None, None, fs)
            im = ax.images[-1]
            im.set_cmap("magma")
            im.set_clim(0, MAX_ENT)
    cax = fig.add_axes([0.35, 0.012, 0.30, 0.010])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, MAX_ENT / 2, MAX_ENT])
    cb.ax.set_xticklabels(["0", f"{MAX_ENT / 2:.2f}", f"{MAX_ENT:.2f}"], fontsize=fs - 1)
    cb.set_label("entropy (nats)", fontsize=fs)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in exts:
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def grade_colour(eg):
    """expected grade (0-3) -> RGB via green (1) - yellow (2) - red (3) (piecewise linear)."""
    eg = np.clip(eg, 1, 3)
    lo = np.floor(eg - 1).astype(int).clip(0, 1)
    t = (eg - 1 - lo)[..., None]
    return GRADE_RGB[lo] * (1 - t) + GRADE_RGB[lo + 1] * t


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/analysis/revision_figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = [Source(lab, d) for lab, d in MODELS]
    for s in src:
        assert set(s.res) == set(SITE), f"{s.label}: pooled maps missing under {s.d}"
    gtt = {ds: gt_table(src[0], ds) for ds in SITE}
    short_cell = {"low disagreement / mild": "mild", "low disagreement / severe": "severe",
                  "high disagreement / moderate": "high disagreement"}
    rows = [(ds, p["stem"], short_cell[p["cell"]]) for ds in SITE for p in select_examples(gtt[ds])]
    summary_figure(rows, src, gtt, out, "Fig2_ROI_examples")
    entropy_figure(rows, src, out, "Fig3_entropy")
    p = src[0]
    err = pd.concat([(p.res[ds].ai_mean - gtt[ds].gt_mean).abs().rename("abs_err").to_frame().assign(ds=ds) for ds in SITE])
    top = err.sort_values("abs_err", ascending=False).head(3)
    summary_figure([(r.ds, stem, f"case {k + 1}") for k, (stem, r) in enumerate(top.iterrows())], src, gtt, out, "FigS1_failure_cases")
    L = ["# ROI example figures (Fig. 2, Fig. 3, Fig. S1)\n",
         f"Columns: input, raters, {', '.join(s.label for s in src)} (maps: {', '.join(str(s.d['19_int'].parent) for s in src)}).\n",
         "Rows of Figs. 2 and 3: " + "; ".join(f"{ds} {stem} ({lab})" for ds, stem, lab in rows) + "\n",
         "Fig. S1: " + "; ".join(f"{r.ds} {stem} (|error| {r.abs_err:.1f})" for stem, r in top.iterrows())]
    (out / "Fig2_ROI_examples_README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
