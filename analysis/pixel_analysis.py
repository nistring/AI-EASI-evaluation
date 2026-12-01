"""Pixel-level Discussion analyses D8, D9, D11 from the maps written by scripts_rev/save_maps.py
or scripts_rev/two_stage_maps.py (maps/<stem>.npz). CPU only.

D8  Uncertainty vs signed distance to the consensus lesion boundary. Consensus = union of the 2 rater masks
    (mean ≥ 0.5 with 2 raters). Distance > 0 inside. Profiles of lesion entropy (binary entropy of lesion_prob),
    per-sign predictive entropy and per-sign grade variance. AUROC of each uncertainty for the pixels where the 2 rater
    masks disagree, over all pixels and within a ±20-px band around the consensus boundary (controls for "uncertainty is
    simply high at edges").
D9  Structure of single sampled maps (sample0 of each member) and of the mode map (argmax of the mean class
    probabilities), against the 10 GT label maps:
      - non-ordinal transitions: share of grade-changing 4-neighbour pairs that jump ≥ 2 grades, and 3↔0 pairs;
      - number of 8-connected lesion components (Σ grades ≥ 2);
      - boundary roughness = lesion perimeter / (2·√(π·area)) (1 = disc).
D11 Pixel calibration: predicted class distribution (`prob`, and the sample frequency `freq`) vs the empirical
    distribution of the 10 rater label maps per pixel. Classwise ECE (15 bins), top-label ECE, Brier score and
    soft cross-entropy, per sign.

Pixels are subsampled with a seed taken from the file name (4096 per image), so all models use the same pixels.

Usage (from the repo root; the map sets of the revision, Supplementary Table S5 = D9):
  python analysis/pixel_analysis.py --out runs/analysis/pixel --workers 6 \
      --maps "Proposed ordinal HPU-Net (3 seeds)=runs/maps/screen_hpunet_fixed_pre_color_b1e-1/{ds}" \
             "Softmax ablation (3 seeds)=runs/maps/hpunet_fixed_b1e-1_softmax/{ds}" \
             "Ordinal U-Net ablation (3-member ens.)=runs/maps/ordunet_fixed_b1e-1/{ds}" \
             "Two-stage ResNet-50, per-rater segmenters (3 seeds)=runs/maps/two_stage_rater_resnet50_soft_last/{ds}"
"""

import argparse
import sys
import time
import warnings
import zlib
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COLORS, INK2, md, savefig, style_axes  # noqa: E402

warnings.filterwarnings("ignore")
SIGNS = ["Erythema", "Edema/Papulation", "Excoriation", "Lichenification"]
DATASETS = {"19_int": "Internal", "19_ext": "External"}
N_PIX = 4096
BINS = np.arange(-40, 42, 2)  # signed distance bin edges (px at 256 res)
BAND = 20
N_ECE = 15


def auroc(score, label):
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def bin_entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def signed_distance(mask):
    m = mask.astype(np.uint8)
    din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return np.where(m > 0, din, -dout)


def transitions(g):
    """g: (H,W) int grades. Returns (#changing pairs, #|Δ|≥2 pairs, #3↔0 pairs) over 4-neighbour pairs."""
    out = np.zeros(3, np.int64)
    for a, b in [(g[:, 1:], g[:, :-1]), (g[1:, :], g[:-1, :])]:
        d = np.abs(a.astype(np.int16) - b.astype(np.int16))
        out += [(d > 0).sum(), (d >= 2).sum(), (d == 3).sum()]
    return out


def lesion_shape(les):
    les = les.astype(np.uint8)
    n, _ = cv2.connectedComponents(les, connectivity=8)
    area = les.sum()
    if area == 0:
        return n - 1, np.nan
    cs, _ = cv2.findContours(les, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cs)
    return n - 1, per / (2 * np.sqrt(np.pi * area))


def structure_metrics(maps):
    """maps: (C,H,W) grades. Per-sign transition counts, lesion components and roughness."""
    tr = np.stack([transitions(maps[c]) for c in range(maps.shape[0])])  # C x 3
    ncomp, rough = lesion_shape(maps.sum(0) >= 2)
    return tr, ncomp, rough


class ECEAcc:
    def __init__(self):
        self.cls = np.zeros((4, 4, N_ECE, 3))  # sign, class, bin, [n, sum p, sum q]
        self.top = np.zeros((4, N_ECE, 3))
        self.brier = np.zeros(4)
        self.ce = np.zeros(4)
        self.n = np.zeros(4)

    def add(self, p, q):
        """p, q: (C, N, 4) predicted and empirical class distributions."""
        p = np.clip(p, 0, 1)
        b = np.minimum((p * N_ECE).astype(int), N_ECE - 1)
        for c in range(p.shape[0]):
            for k in range(4):
                np.add.at(self.cls[c, k], (b[c, :, k], 0), 1)
                np.add.at(self.cls[c, k], (b[c, :, k], 1), p[c, :, k])
                np.add.at(self.cls[c, k], (b[c, :, k], 2), q[c, :, k])
            j = p[c].argmax(-1)
            conf = p[c, np.arange(p.shape[1]), j]
            acc = q[c, np.arange(p.shape[1]), j]
            bb = np.minimum((conf * N_ECE).astype(int), N_ECE - 1)
            np.add.at(self.top[c], (bb, 0), 1)
            np.add.at(self.top[c], (bb, 1), conf)
            np.add.at(self.top[c], (bb, 2), acc)
            self.brier[c] += ((p[c] - q[c]) ** 2).sum(-1).sum()
            self.ce[c] += -(q[c] * np.log(np.clip(p[c], 1e-4, 1))).sum(-1).sum()
            self.n[c] += p.shape[1]

    def result(self):
        rows = []
        for c in range(4):
            cl = self.cls[c]
            ece_k = [(np.abs(cl[k, :, 1] - cl[k, :, 2]).sum()) / max(cl[k, :, 0].sum(), 1) for k in range(4)]
            t = self.top[c]
            rows.append(dict(sign=SIGNS[c], classwise_ece=np.mean(ece_k), top_label_ece=np.abs(t[:, 1] - t[:, 2]).sum() / max(t[:, 0].sum(), 1),
                             brier=self.brier[c] / self.n[c], soft_ce=self.ce[c] / self.n[c], n_pixels=int(self.n[c])))
        return rows, self.top


def analyse_dir(label, ds, d):
    files = sorted(Path(d, "maps").glob("*.npz"))
    if not files:
        return None
    prof = {k: np.zeros((len(BINS) + 1, 2)) for k in ["lesion_entropy"] + [f"entropy {s}" for s in SIGNS] + [f"grade_var {s}" for s in SIGNS]}
    auc_s, auc_l, auc_band_s, auc_band_l = [], [], [], []
    ece = {"prob": ECEAcc(), "freq": ECEAcc()}
    struct = []
    for f in files:
        z = np.load(f)
        masks = z["masks"].astype(bool)  # 2HW
        grades = z["grades"].astype(int)  # 5C
        cons = masks.any(0)
        sd = signed_distance(cons)
        dis = masks[0] != masks[1]
        H, W = cons.shape
        rng = np.random.default_rng(zlib.crc32(f.stem.encode()))
        idx = rng.choice(H * W, size=min(N_PIX, H * W), replace=False)
        lp = z["lesion_prob"].astype(np.float32).ravel()[idx]
        ent = z["entropy"].astype(np.float32).reshape(4, -1)[:, idx]
        gv = z["grade_var"].astype(np.float32).reshape(4, -1)[:, idx]
        dd = sd.ravel()[idx]
        lab = dis.ravel()[idx]
        scores = {"lesion_entropy": bin_entropy(lp), **{f"entropy {s}": ent[c] for c, s in enumerate(SIGNS)},
                  **{f"grade_var {s}": gv[c] for c, s in enumerate(SIGNS)}}
        bi = np.digitize(dd, BINS)
        for k, v in scores.items():
            np.add.at(prof[k], (bi, 0), 1)
            np.add.at(prof[k], (bi, 1), v)
        auc_s.append(np.stack(list(scores.values()), 1))
        auc_l.append(lab)
        band = np.abs(dd) <= BAND
        auc_band_s.append(auc_s[-1][band])
        auc_band_l.append(lab[band])
        # D11: empirical distribution of the 10 GT maps per pixel
        gt = (masks[:, None, :, :, None] * grades.T[None, :, None, None, :]).reshape(2, 4, -1, 5)[..., idx, :]  # 2 C N 5  (rater a, sign, px, rater s)
        q = np.stack([(gt == k).mean((0, 3)) for k in range(4)], -1)  # C N 4
        for key in ["prob", "freq"]:
            p = z[key].astype(np.float32).reshape(4, -1, 4)[:, idx] / 255.0
            p = p / np.clip(p.sum(-1, keepdims=True), 1e-6, None)
            ece[key].add(p, q)
        # D9: structure of single samples, the mode map and the GT maps
        s0 = z["sample0"]  # K C H W
        mode = z["prob"].argmax(-1)  # C H W
        for name, maps_list in [("sample", list(s0)), ("mode", [mode]),
                                ("GT", [(masks[a][None] * grades[s][:, None, None]) for a in range(2) for s in range(5)])]:
            for mm in maps_list:
                tr, ncomp, rough = structure_metrics(np.asarray(mm))
                struct.append(dict(model=label, dataset=DATASETS[ds], source=name, file=f.name, changing_pairs=tr[:, 0].sum(),
                                   jump2_pairs=tr[:, 1].sum(), jump3_pairs=tr[:, 2].sum(), n_components=ncomp, roughness=rough,
                                   lesion_frac=float((np.asarray(mm).sum(0) >= 2).mean())))
    S = np.concatenate(auc_s)
    Lb = np.concatenate(auc_l)
    Sb = np.concatenate(auc_band_s)
    Lbb = np.concatenate(auc_band_l)
    names = list(prof)
    auc_rows = [dict(model=label, dataset=DATASETS[ds], score=n, auroc_all=auroc(S[:, j], Lb), auroc_band=auroc(Sb[:, j], Lbb),
                     prevalence_all=Lb.mean(), prevalence_band=Lbb.mean(), n_images=len(files)) for j, n in enumerate(names)]
    prof_rows = []
    centers = np.r_[BINS[0] - 1, (BINS[:-1] + BINS[1:]) / 2, BINS[-1] + 1]
    for k, a in prof.items():
        for b in range(len(centers)):
            if a[b, 0] > 0:
                prof_rows.append(dict(model=label, dataset=DATASETS[ds], score=k, distance=centers[b], n=int(a[b, 0]), mean=a[b, 1] / a[b, 0]))
    ece_rows = []
    rel = {}
    for key, acc in ece.items():
        rows, top = acc.result()
        for r in rows:
            ece_rows.append(dict(model=label, dataset=DATASETS[ds], distribution=key, **r))
        rel[key] = top
    return auc_rows, prof_rows, ece_rows, struct, rel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", required=True, help='"label=dir" with {ds} placeholder for 19_int / 19_ext')
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--out", default="runs/analysis/pixel")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "svg.fonttype": "none"})
    t0 = time.time()
    A, P, E, S, REL = [], [], [], [], {}
    tasks = []
    for item in args.maps:
        label, _, tmpl = item.partition("=")
        for ds in args.datasets:
            tasks.append((label, ds, tmpl.format(ds=ds)))
    from multiprocessing import Pool

    with Pool(min(args.workers, len(tasks))) as pool:
        results = pool.starmap(analyse_dir, tasks)
    for (label, ds, d), r in zip(tasks, results):
        if True:
            if r is None:
                print(f"[pixel] no maps in {d} — skipped")
                continue
            a, p, e, s, rel = r
            A += a
            P += p
            E += e
            S += s
            REL[(label, ds)] = rel
            print(f"[pixel] {label} {ds}: {a[0]['n_images']} images ({time.time() - t0:.0f}s)", flush=True)
    if not A:
        raise SystemExit("no maps found")
    A, P, E, S = map(pd.DataFrame, (A, P, E, S))
    A.to_csv(out / "D8_auroc.csv", index=False)
    P.to_csv(out / "D8_distance_profile.csv", index=False)
    E.to_csv(out / "D11_calibration.csv", index=False)
    S.to_csv(out / "D9_structure_per_map.csv", index=False)
    s9 = S.groupby(["model", "dataset", "source"]).agg(n_maps=("file", "size"), changing_pairs=("changing_pairs", "sum"),
                                                        jump2=("jump2_pairs", "sum"), jump3=("jump3_pairs", "sum"),
                                                        components=("n_components", "mean"), components_median=("n_components", "median"),
                                                        roughness=("roughness", "mean"), lesion_frac=("lesion_frac", "mean")).reset_index()
    s9["share_jump2_of_changes"] = s9.jump2 / s9.changing_pairs
    s9["share_3to0_of_changes"] = s9.jump3 / s9.changing_pairs
    s9.to_csv(out / "D9_structure_summary.csv", index=False)

    # figures
    models = list(dict.fromkeys(A.model))
    fig, axes = plt.subplots(1, len(args.datasets), figsize=(5 * len(args.datasets), 3.4), squeeze=False)
    for ax, ds in zip(axes[0], [DATASETS[d] for d in args.datasets]):
        for i, m in enumerate(models):
            d = P[(P.model == m) & (P.dataset == ds) & (P.score == "lesion_entropy")]
            ax.plot(d.distance, d["mean"], color=COLORS[i % len(COLORS)], lw=2, label=m)
        ax.axvline(0, color=INK2, lw=0.8, ls="--")
        ax.set_xlabel("signed distance to consensus boundary (px; > 0 inside)", fontsize=8)
        ax.set_ylabel("lesion entropy (nats)", fontsize=8)
        ax.set_title(ds, loc="left", fontsize=9)
        style_axes(ax)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    savefig(fig, out / "figs", "D8_uncertainty_vs_distance")
    fig, axes = plt.subplots(1, len(args.datasets), figsize=(4.2 * len(args.datasets), 3.8), squeeze=False)
    for ax, ds in zip(axes[0], args.datasets):
        for i, m in enumerate(models):
            if (m, ds) not in REL:
                continue
            t = REL[(m, ds)]["prob"].sum(0)  # bins x 3 over signs
            ok = t[:, 0] > 0
            ax.plot(t[ok, 1] / t[ok, 0], t[ok, 2] / t[ok, 0], marker="o", ms=3, color=COLORS[i % len(COLORS)], lw=1.5, label=m)
        ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1)
        ax.set_xlabel("predicted probability of the top class", fontsize=8)
        ax.set_ylabel("fraction of rater maps with that class", fontsize=8)
        ax.set_title(DATASETS[ds], loc="left", fontsize=9)
        style_axes(ax)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    savefig(fig, out / "figs", "D11_reliability")

    # report
    L = ["# Pixel-level analyses D8, D9, D11\n",
         f"Generated by `analysis/pixel_analysis.py` from the per-image maps of `scripts_rev/save_maps.py` / `two_stage_maps.py`. "
         f"{N_PIX} pixels per image (same pixels for every model), runtime {time.time() - t0:.0f} s. Map sets: "
         + "; ".join(f"`{x}`" for x in args.maps) + "\n",
         "## D8. Uncertainty at the lesion border\n",
         f"AUROC of each pixel-uncertainty score for the pixels where the 2 rater masks disagree; 'band' = only pixels within ±{BAND} px of the "
         "consensus (union) boundary. Profiles: `D8_distance_profile.csv`, `figs/D8_uncertainty_vs_distance.png`.\n",
         md(A.pivot_table(index=["dataset", "score"], columns="model", values="auroc_all").reset_index()),
         "\nWithin the boundary band:\n",
         md(A.pivot_table(index=["dataset", "score"], columns="model", values="auroc_band").reset_index()),
         f"\nPrevalence of disagreement pixels: all {A.prevalence_all.iloc[0]:.3f}, band {A.prevalence_band.iloc[0]:.3f} (first map set).\n",
         "## D9. Structure of the predicted maps\n",
         "`sample` = one sampled map per member; `mode` = argmax of the mean class probabilities; `GT` = the 10 rater label maps "
         "(constant grade inside each mask, so their 3↔0 transitions are mask edges of grade-3 annotations). Jump shares are over "
         "4-neighbour pairs whose grade changes; components = 8-connected lesion components (Σ grades ≥ 2); roughness = "
         "perimeter / (2√(π·area)).\n",
         md(s9[["model", "dataset", "source", "n_maps", "share_jump2_of_changes", "share_3to0_of_changes", "components", "components_median", "roughness", "lesion_frac"]]),
         "\n## D11. Pixel calibration vs the empirical rater distribution\n",
         "`prob` = mean of the model's class probabilities over samples; `freq` = frequency of the sampled argmax grades. Target = "
         "fraction of the 10 rater label maps with each grade at that pixel.\n",
         md(E.groupby(["model", "dataset", "distribution"])[["classwise_ece", "top_label_ece", "brier", "soft_ce"]].mean().reset_index()),
         "\nPer sign: `D11_calibration.csv`; reliability diagram (top label, `prob`, signs pooled): `figs/D11_reliability.png`.\n"]
    (out / "REPORT_PIXEL.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[pixel] done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
