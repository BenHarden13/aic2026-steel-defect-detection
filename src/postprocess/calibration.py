"""Deterministic score calibration, fragment suppression, and empirical-Bayes prior adjustment.

Modules implemented here (stages 1–3 of the 5-stage post-processing pipeline):
1. Confidence-guarded longitudinal-crack fragment suppression:
   Decays main-window crack fragments heavily contained inside a 2048px long-window
   prediction (IoS >= 0.8), guarded by `score_long >= 0.5 * score_main` so weak
   long-window predictions cannot harm true local detections.
2. Source-aware internal tile-boundary fragment suppression:
   Uses exact window-origin metadata (`sidecar`) to identify predictions touching an
   internal tile cut (not the true image border) that are subsumed by a larger complete
   prediction from an adjacent overlapping window, and decays their confidence.
3. Hierarchical empirical-Bayes logit calibration:
   Applies production-line prior + per-board log residual (falling back to same-line
   neighbor boards within +/-50 IDs when unseen) + 3-bin lateral spatial shift.
   Leaves detection counts (TP/FP) unchanged and improves pure ranking mAP@0.5.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.constants import DEFECT_CLASSES, EDGE_FRAGMENT_FACTORS
from src.data.parse_voc import extract_board_id
from src.postprocess.fit_priors import infer_line_family


def apply_logit_shift(scores: np.ndarray, delta_logit: np.ndarray) -> np.ndarray:
    """Shift probabilities in logit space: sigmoid(logit(p) + delta)."""
    p = np.clip(np.asarray(scores, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    logit = np.log(p) - np.log1p(-p) + np.asarray(delta_logit, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-logit))


def scalar_logit_shift(prob: float, delta: float) -> float:
    """Exact scalar logit shift preserving numerical stability near 0 and 1."""
    if delta == 0.0:
        return prob
    return prob * math.exp(delta) / (1.0 + prob * math.expm1(delta))


def long_window_guarded_decay(
    img_ids: np.ndarray,
    cls_ids: np.ndarray,
    scores: np.ndarray,
    boxes_xyxy: np.ndarray,
    is_long_window: np.ndarray,
    zonglie_idx: int,
    ios_threshold: float = 0.8,
    evidence_ratio: float = 0.5,
    decay_factor: float = 0.8,
) -> np.ndarray:
    """Decay main-window longitudinal-crack fragments supported by a confident long-window box."""
    out = np.asarray(scores, dtype=np.float64).copy()
    main_z = np.flatnonzero((cls_ids == zonglie_idx) & ~is_long_window)
    long_z = np.flatnonzero(is_long_window)

    for im in np.unique(img_ids[long_z]):
        m_idx = main_z[img_ids[main_z] == im]
        l_idx = long_z[img_ids[long_z] == im]
        if m_idx.size == 0:
            continue
        a = boxes_xyxy[m_idx]
        b = boxes_xyxy[l_idx]
        inter = np.clip(
            np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]),
            0.0,
            None,
        ).prod(axis=2)
        area_a = np.maximum((a[:, 2:] - a[:, :2]).prod(axis=1)[:, None], 1e-9)
        ios = inter / area_a

        # Best long-window score among containers meeting IoS >= threshold
        best_long = np.where(ios >= ios_threshold, out[l_idx][None, :], 0.0).max(axis=1)
        should_decay = (best_long > 0.0) & (best_long >= evidence_ratio * out[m_idx])
        out[m_idx[should_decay]] *= decay_factor

    return out


def touches_internal_tile_edge(
    box_xyxy: np.ndarray | list[float],
    source: dict[str, Any],
    img_h: int,
    img_w: int,
    margin_px: float = 2.0,
) -> bool:
    """Return True iff `box_xyxy` touches an internal sliding-window cut (not the true image border)."""
    x0, y0 = source["x0"], source["y0"]
    size = source["size"]
    valid_w, valid_h = source["valid_w"], source["valid_h"]
    return bool(
        (x0 > 0 and (box_xyxy[0] - x0) <= margin_px)
        or (y0 > 0 and (box_xyxy[1] - y0) <= margin_px)
        or (x0 + valid_w < img_w and (x0 + size - box_xyxy[2]) <= margin_px)
        or (y0 + valid_h < img_h and (y0 + size - box_xyxy[3]) <= margin_px)
    )


def apply_intra_image_relative_shaping(
    img_ids: np.ndarray,
    cls_ids: np.ndarray,
    scores: np.ndarray,
    target_cls_idx: int,
    exponent: float = 1.0,
) -> np.ndarray:
    """Apply `s <- s * (s / max_img_cls_score)^exponent` for a target class (default: zonglie)."""
    out = np.asarray(scores, dtype=np.float64).copy()
    mask = cls_ids == target_cls_idx
    if not np.any(mask) or exponent == 0.0:
        return out
    for im in np.unique(img_ids[mask]):
        idx = np.flatnonzero(mask & (img_ids == im))
        gmax = max(float(out[idx].max()), 1e-12)
        out[idx] = out[idx] * (out[idx] / gmax) ** exponent
    return out


def compute_image_calibration_factors(
    priors: dict[str, Any],
    stem: str,
    img_width: int,
    use_neighbor_fallback: bool = True,
) -> dict[str, Any]:
    """Compute per-image board residual, neighbor-board fallback, and lateral spatial shifts."""
    n_cls = len(DEFECT_CLASSES)
    table = {(r["family"], r["board"]): r for r in priors["board"]}
    family_rates = np.asarray(priors["board_family_rates"], dtype=np.float64)
    disabled_idx = [DEFECT_CLASSES.index(name) for name in priors.get("board_disabled", [])]

    extra_weight = np.full(n_cls, 0.5, dtype=np.float64)
    extra_weight[disabled_idx] = -0.5

    fam = infer_line_family(stem)
    board_id = extract_board_id(stem)
    known = table.get((fam, board_id))

    board_res = np.asarray(known["log_residual"], dtype=np.float64) if known else np.zeros(n_cls)
    extra_shift = extra_weight * board_res

    if use_neighbor_fallback and known is None:
        numeric_id = int(board_id.lstrip("C"))
        window = int(priors.get("neighbor_window", 50))
        neighbors = [
            rec
            for (r_fam, r_board), rec in table.items()
            if r_fam == fam and abs(int(r_board.lstrip("C")) - numeric_id) <= window
        ]
        if neighbors:
            counts = sum(np.asarray(r["counts"], dtype=np.float64) for r in neighbors)
            frames = sum(float(r["frames"]) for r in neighbors)
            pseudo = float(priors.get("board_pseudo", 20.0))
            lo, hi = priors.get("board_ratio_clip", [0.5, 2.0])
            base_rate = np.maximum(family_rates[fam], 1e-12)
            ratio = np.clip((counts + pseudo * base_rate) / (frames + pseudo) / base_rate, lo, hi)
            nb_res = np.log(ratio)
            nb_res[disabled_idx] = 0.0
            extra_shift = float(priors.get("neighbor_strength", 0.5)) * nb_res

    return {
        "width": float(img_width),
        "board_residual": board_res,
        "extra_shift": extra_shift,
        "spatial_shift": np.asarray(priors["spatial_log_shift"][fam], dtype=np.float64),
    }


def calibrate_head_score(
    score: float,
    cls_idx: int,
    box_xyxy: list[float],
    factors: dict[str, Any],
    tail_offset: float = 0.0002,
) -> float:
    """Apply hierarchical board + neighbor + lateral spatial calibration to a head prediction."""
    p = max(1e-12, min(1.0 - 1e-12, score - tail_offset))
    br = float(factors["board_residual"][cls_idx])
    if br != 0.0:
        score = round(tail_offset + scalar_logit_shift(p, 0.5 * br), 10)
        p = max(1e-12, min(1.0 - 1e-12, score - tail_offset))

    cx = max(0.0, min(1.0, 0.5 * (box_xyxy[0] + box_xyxy[2]) / factors["width"]))
    x_bin = 0 if cx < 0.25 else (1 if cx < 0.75 else 2)
    delta = float(factors["extra_shift"][cls_idx]) + float(factors["spatial_shift"][cls_idx, x_bin])
    if delta != 0.0:
        score = round(tail_offset + scalar_logit_shift(p, delta), 10)
    return score
