"""Shared constants, loaders and metrics of the revision analysis scripts (CPU only).

`load_roi` reads the paper's saved ROI test outputs and needs the local `paper_runs` link (the paper's lightning_logs):
  paper_runs/{0.0,0.0_no_ordinal_reg,0.0_deterministic,0.0_both}/version_*/results/{19_int,19_ext}/{results.pkl,easi.csv}
It is used for the ground truth (and the image order) of the ROI test sets.
"""

import pickle
import re
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

warnings.filterwarnings("ignore")

MODELS = {
    "0.0": "Ordinal HPU-Net",
    "0.0_no_ordinal_reg": "HPU-Net (softmax)",
    "0.0_deterministic": "Ordinal U-Net",
    "0.0_both": "U-Net",
}
DATASETS = {"19_int": "Internal", "19_ext": "External"}
SIGNS = ["Erythema", "Edema/Papulation", "Excoriation", "Lichenification"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ----------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------
def spearman_last(a, b):
    """Spearman rho along the last axis (broadcasting); NaN when either side is constant."""
    ra = rankdata(a, axis=-1)
    rb = rankdata(b, axis=-1)
    ra = ra - ra.mean(-1, keepdims=True)
    rb = rb - rb.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(-1) / np.sqrt((ra**2).sum(-1) * (rb**2).sum(-1))


def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


def savefig(fig, figdir, name):
    fig.savefig(figdir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(figdir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def summarise(per_run, boot=None):
    """per_run: (V,) values; boot: (N_BOOT,) bootstrap distribution of the reported statistic."""
    per_run = np.asarray(per_run, float)
    out = dict(value=np.nanmean(per_run), sd=np.nanstd(per_run, ddof=1) if len(per_run) > 1 else np.nan)
    if boot is not None:
        out["ci_lo"], out["ci_hi"] = np.nanquantile(boot, [0.025, 0.975])
    else:
        out["ci_lo"] = out["ci_hi"] = np.nan
    return out


def energy_distance(x, y):
    """x: (V,B,T) samples, y: (B,R) annotations -> (V,B) EASI-level energy distance, unbiased U-statistic:
    2 E|X - Y| - E|X - X'| - E|Y - Y'|, where the within-sample terms exclude the diagonal (pairs i != j), i.e. the
    sums of |x_i - x_j| and |y_i - y_j| are divided by T(T-1) and R(R-1)."""
    T, R = x.shape[-1], y.shape[-1]
    eyy = np.abs(y[:, :, None] - y[:, None]).sum((1, 2)) / (R * (R - 1))
    exy = np.abs(x[..., :, None] - y[None, :, None, :]).mean((-1, -2))
    exx = np.abs(x[..., :, None] - x[..., None, :]).sum((-1, -2)) / (T * (T - 1))
    return 2 * exy - exx - eyy[None]


# ----------------------------------------------------------------------------------------------------
# ROI data (the paper's saved test outputs)
# ----------------------------------------------------------------------------------------------------
def load_roi(repo):
    data, issues = {}, []
    for ds in DATASETS:
        ref = None
        for mdir, mname in MODELS.items():
            files = sorted(
                (repo / "paper_runs" / mdir).glob(f"version_*/results/{ds}/results.pkl"),
                key=lambda p: int(re.search(r"version_(\d+)", str(p)).group(1)),
            )
            assert len(files) == 5, (mdir, ds, files)
            R, names = [], []
            for f in files:
                with open(f, "rb") as fh:
                    r = pickle.load(fh)
                n_nan = int(sum(np.isnan(np.asarray(v, float)).sum() for v in r.values()))
                if n_nan:
                    raise ValueError(f"{mdir}/{f.parts[-4]}/{ds}: {n_nan} NaN values in {f}")
                R.append({k: np.asarray(v, np.float64) for k, v in r.items()})
                names.append(pd.read_csv(f.parent / "easi.csv", index_col=0).index.tolist())
            for r, nm in zip(R, names):  # identical image order across versions and models
                if ref is None:
                    ref = dict(gt_area=r["gt_area"], gt_sev=r["gt_severity"], gt_easi=r["gt_easi"], names=nm)
                assert r["gt_area"].shape[0] == len(ref["names"])
                assert np.array_equal(r["gt_area"], ref["gt_area"])
                assert np.array_equal(r["gt_severity"], ref["gt_sev"])
                assert np.array_equal(r["gt_easi"], ref["gt_easi"])
                assert nm == ref["names"]
            for r, f in zip(R, files):  # easi.csv must equal the sample-mean of results.pkl
                csv = pd.read_csv(f.parent / "easi.csv", index_col=0).values
                assert np.allclose(csv, r["easi"].mean(1), atol=1e-3), f
            D = dict(
                versions=[f.parts[-4] for f in files],
                area=np.stack([r["area"] for r in R]),  # V,B,T
                sev=np.stack([r["severity"] for r in R]),  # V,B,T,4
                easi=np.stack([r["easi"] for r in R]),  # V,B,T,4
                ged=np.stack([r["ged"] for r in R]),  # V,B
                stochastic=bool(np.stack([r["easi"] for r in R]).sum(-1).std(-1).max() > 1e-6),
            )
            data[(mname, ds)] = D
        # gt_easi combo index = a*5+s (main.py test_step: gt_area[:, :, None, None] * grade[:, None])
        assert np.allclose(ref["gt_easi"].reshape(-1, 2, 5, 4), ref["gt_area"][:, :, None, None] * ref["gt_sev"][:, None])
        data[("GT", ds)] = ref
    return data, issues
