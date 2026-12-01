"""Supplementary Fig. S2: whole-body lesion-segmentation errors by anatomical site, submitted vs revised model, as
privacy-preserving silhouettes (no photograph). Selection rule: for each site group (hands, feet, face), among the 82
held-out adult photos whose silhouette shows that site (hand annotations, local file), the photo with the median false-positive
fraction of the submitted model (lower median for even counts). CPU only.
Run from the repo root after site_review.py: python analysis_wb/site_review/site_figure.py OUT_DIR"""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "runs/analysis/site_review")  # annotations.py: per-photo hand annotations, kept with the data
from annotations import ADULT  # noqa: E402
from site_review import COL, OUT  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
st = pd.read_csv(OUT / "per_photo_stats_anon.csv")
st = st[st.set == "adult"]
idmap = pd.read_csv(OUT / "private_id_map.csv")
idmap = idmap[idmap.set == "adult"]
a2s = dict(zip(idmap.anon, idmap.stem))

GROUPS = [("Hands", ("hand", "fingers")), ("Feet", ("foot", "toes")), ("Face", ("face",))]
rows = []
for name, sites in GROUPS:
    cand = [a for a, v in ADULT.items() if isinstance(v, dict) and any(s in v for s in sites)]
    sub = st[(st.model == "submitted") & st.anon.isin(cand)].sort_values(["fpf", "anon"]).reset_index(drop=True)
    pick = sub.iloc[(len(sub) - 1) // 2].anon
    rows.append((name, pick, len(cand)))
print("selection:", rows)

from site_review import fit  # noqa: E402

fig, axes = plt.subplots(2, len(rows), figsize=(7.0, 5.2), squeeze=False)
for c, (name, anon, n) in enumerate(rows):
    for i, m in enumerate(("submitted", "revised")):
        img = fit(cv2.imread(str(OUT / "cache" / "adult" / f"{a2s[anon]}__{m}.png"))[..., ::-1], 900)
        r = st[(st.anon == anon) & (st.model == m)].iloc[0]
        ax = axes[i, c]
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:
            ax.set_title(name, fontsize=9)
        ax.text(0.5, -0.02, f"FPF {r.fpf:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=8)
        if c == 0:
            ax.set_ylabel("Submitted model" if m == "submitted" else "Revised model", fontsize=9)
h = [Patch(color=np.array(COL[k]) / 255, label=lab) for k, lab in
     [("tp", "true positive"), ("fp", "false positive"), ("fn", "false negative"), ("tn", "non-lesional skin")]]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ("png", "pdf", "svg"):
    fig.savefig(out / f"FigS2_wb_error_by_site.{ext}", dpi=300, bbox_inches="tight")
(out / "FigS2_wb_error_by_site_README.md").write_text(
    "Supplementary Fig. S2: " + __doc__.split("\n")[1] + "\nRows (site, anonymised photo, photos showing the site): "
    + "; ".join(f"{a} {b} (n = {c})" for a, b, c in rows) + "\n", encoding="utf-8")
