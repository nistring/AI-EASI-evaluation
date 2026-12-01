import numpy as np
import yaml
from easydict import EasyDict as edict
import torch

def load_config(path):
    with open(path) as f:
        config = edict(yaml.load(f, Loader=yaml.FullLoader))
        return config


def cal_EASI(preds, lesion_threshold=2, area_mode="continuous", return_frac=False, severity_mode="paper",
             severity_round=None):
    """EASI components from sampled grade maps.

    Args:
        preds: integer grades, B x N(samples) x C(signs) x P(pixels).
        lesion_threshold (int): a pixel is lesional if the sum of its grades over the signs is >= this value.
            The default 2 is the original rule (sum > 1).
        area_mode (str): "continuous" (original piecewise-linear) or "discrete" (clinical EASI bins), see area2score.
        return_frac (bool): also return the raw per-sample lesion fraction (B x N).
        severity_mode (str): "paper" (default, submitted paper): mean grade over ALL pixels / sample-averaged lesion fraction, which
            can exceed 3. "lesion_mean": per sample, the mean grade over that sample's own lesional pixels
            (bounded to [0, 3], EASI's "typical severity of affected skin"), and EASI_t = AreaScore(area_t) * severity_t,
            i.e. each sample is scored like one annotation (one mask x one grader).
        severity_round (float or None): with "lesion_mean", round severities to this step (e.g. 0.5); None = no rounding.
    """
    if severity_mode == "lesion_mean":
        lesion = preds.sum(2) >= lesion_threshold  # BNP
        n_lesion = lesion.sum(-1)  # BN
        area_frac_t = n_lesion.float() / lesion.shape[-1]  # BN
        sev = (preds.float() * lesion.unsqueeze(2)).sum(-1) / n_lesion.clamp_min(1).unsqueeze(-1)  # BNC, 0 if no lesion
        if severity_round:
            sev = torch.round(sev / severity_round) * severity_round
        area_frac = area_frac_t.cpu().numpy()
        area_score = area2score(area_frac[..., None].copy(), area_mode)  # BN1
        severity = sev.cpu().numpy() * area_score.astype(bool)  # BNC
        easi = area_score * severity  # BNC
        if return_frac:
            return area_score.squeeze(-1), severity, easi, area_frac
        return area_score.squeeze(-1), severity, easi
    elif severity_mode != "paper":
        raise ValueError(f"unknown severity_mode {severity_mode!r}")

    # area
    area = (preds.sum(2) >= lesion_threshold).reshape(preds.shape[:2] + (-1,)).float().mean(-1, keepdims=True).cpu().numpy()  # BN1
    area_frac = area.squeeze(-1)  # BN
    mean_area = area.mean(1, keepdims=True) # B11
    area = area2score(area, area_mode)  # BN1

    # severity
    severity = preds.float().mean(-1).cpu().numpy() / mean_area  # BNC
    # severity = 0.5 * (severity + severity.mean(2, keepdims=True))  # BNC
    severity = np.where(np.isnan(severity), 0, severity * area.astype(bool))  # BNC

    # easi
    easi = area2score(mean_area, area_mode) * severity  # BNC

    if return_frac:
        return area.squeeze(-1), severity, easi, area_frac
    return area.squeeze(-1), severity, easi


# Clinical EASI area bins: 0: <1%, 1: 1-<10%, 2: 10-<30%, 3: 30-<50%, 4: 50-<70%, 5: 70-<90%, 6: >=90%
AREA_BINS = (0.01, 0.1, 0.3, 0.5, 0.7, 0.9)


def area2score(area, mode="continuous"):
    """A mapping function that converts 0-1 scale area proportion to area score for EASI.

    Args:
        area (np.ndarray or torch.Tensor): Proportion of area in 0-1 scale.
        mode (str): "continuous" (default; piecewise-linear, as in the paper) or "discrete" (clinical integer bins).

    Returns:
        np.ndarray: Converted area score.
    """
    if mode == "discrete":
        score = area * 0.0
        for b in AREA_BINS:
            score = score + (area >= b)
        return score
    elif mode != "continuous":
        raise ValueError(f"Unknown area mode: {mode}")
    score = 6.25 * area + 0.375
    score[area > 0.9] = 6.
    score[area < 0.1] = 1.
    score[area < 0.01] = 0.
    return score


def heatmap(ori, pred):
    """Overlays heatmap results on an original image.

    Args:
        ori (torch.Tensor): H x W x 3
        pred (torch.HalfTensor): C x H x W x 4

    Returns:
        np.ndarray: C x H x W x 3
    """
    return np.clip(
        (pred[:, :, :, 1:, np.newaxis] * np.array([[0, 255, 127], [0, 255, 255], [0, 0, 255]])).sum(-2)
        + ori[np.newaxis, :, :, :] * pred[..., [0]],
        0.0,
        255,
    ).astype(np.uint8)


def generalized_energy_distance(s, y, norm=None):
    """Calculate the generalized energy distance(maximum mean discrepancy) with L1 distance as a kernel

    Args:
        s (torch.Tensor): samples; B x N x C x H x W
        y (torch.Tensor): ground truth; B x M x C x H x W
        norm (float, optional): value range used to rescale the labels to 0-1. Defaults to C - 1
            (grades 0-3 with C = 4 signs, as in the paper). Use 1 for binary maps.

    Returns:
        torch.Tensor: Generalized energy distance for each batch.
    """
    B, N, C, H, W = s.shape
    M = y.shape[1]

    # 0-3 to 0-1 scale
    if norm is None:
        norm = C - 1
    s = s / norm
    y = y / norm

    s_flat = s.view(B, N, -1)
    y_flat = y.view(B, M, -1)

    dSY = torch.cdist(s_flat, y_flat, p=1).mean((1, 2))
    dSS = torch.cdist(s_flat, s_flat, p=1).mean((1, 2))
    dYY = torch.cdist(y_flat, y_flat, p=1).mean((1, 2))

    ged = ((2 * dSY - dSS - dYY) / C / H / W).cpu().numpy()
    return ged