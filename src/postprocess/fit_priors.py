"""Fit offline empirical-Bayes statistical priors strictly from training annotations.

Note on data privacy & reproducibility:
Per competition data confidentiality rules, no proprietary board IDs or training
label tables are included in this repository. Use this script on your own training
source COCO JSON (produced by `src.data.parse_voc`) to generate a `priors.json`
file consumed by `src.postprocess.calibration`.

Fitted statistics:
1. Production-line family class density prior `log(rate_{c, line} / rate_{c, global})`
   smoothed with pseudocount `m_line = 100`.
2. Per-board conditional log residual `log(rate_{c, board} / rate_{c, line})`
   smoothed with pseudocount `m_board = 20` and clipped to `[0.5, 2.0]`.
3. Lateral 3-bin spatial position shift (`[0, 0.25)`, `[0.25, 0.75)`, `[0.75, 1.0]`)
   smoothed with pseudocount `m_spatial = 100` and clipped to `[0.5, 2.0]`.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from src.constants import BOARD_PRIOR_EXCLUDED_CLASSES, DEFECT_CLASSES
from src.data.parse_voc import extract_board_id


def infer_line_family(stem: str) -> int:
    """Classify an image stem into production-line family: 0=C-line, 1=H-line(hyphen), 2=U-line."""
    if stem.startswith("C"):
        return 0
    return 1 if re.match(r"^\d+-Raw", stem) else 2


def fit_empirical_bayes_priors(
    source_coco: dict,
    exclude_stems: set[str] | None = None,
    line_pseudo: float = 100.0,
    board_pseudo: float = 20.0,
    spatial_pseudo: float = 100.0,
    ratio_clip: tuple[float, float] = (0.5, 2.0),
) -> dict:
    """Fit smoothed line, board-residual, and lateral-bin priors from training COCO annotations."""
    exclude = exclude_stems or set()
    n_cls = len(DEFECT_CLASSES)
    cat_id_to_idx = {c["id"]: DEFECT_CLASSES.index(c["name"]) for c in source_coco["categories"]}

    anns_by_img: dict[int, list[dict]] = collections.defaultdict(list)
    for ann in source_coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    line_frames = np.zeros(3, dtype=np.float64)
    line_counts = np.zeros((3, n_cls), dtype=np.float64)
    board_frames: dict[tuple[int, str], int] = collections.Counter()
    board_counts: dict[tuple[int, str], np.ndarray] = {}
    spatial_counts = np.zeros((3, n_cls, 3), dtype=np.float64)  # [line, cls, x_bin]

    for im in source_coco["images"]:
        stem = Path(im["file_name"]).stem
        if stem in exclude:
            continue
        fam = infer_line_family(stem)
        board = extract_board_id(stem)
        width = float(im["width"])

        line_frames[fam] += 1.0
        board_frames[(fam, board)] += 1
        if (fam, board) not in board_counts:
            board_counts[(fam, board)] = np.zeros(n_cls, dtype=np.float64)

        for ann in anns_by_img.get(im["id"], []):
            c = cat_id_to_idx[ann["category_id"]]
            line_counts[fam, c] += 1.0
            board_counts[(fam, board)][c] += 1.0

            x, _, bw, _ = ann["bbox"]
            cx = max(0.0, min(1.0, (x + 0.5 * bw) / max(width, 1.0)))
            x_bin = 0 if cx < 0.25 else (1 if cx < 0.75 else 2)
            spatial_counts[fam, c, x_bin] += 1.0

    # 1. Production-line log prior
    total_frames = max(float(line_frames.sum()), 1.0)
    global_rate = line_counts.sum(axis=0) / total_frames  # [n_cls]
    line_rates = np.zeros((3, n_cls), dtype=np.float64)
    line_log_weights = np.zeros((n_cls, 3), dtype=np.float64)
    for fam in range(3):
        smoothed = (line_counts[fam] + line_pseudo * global_rate) / (line_frames[fam] + line_pseudo)
        line_rates[fam] = smoothed
        line_log_weights[:, fam] = np.log(
            np.maximum(smoothed, 1e-12) / np.maximum(global_rate, 1e-12)
        )

    # 2. Per-board residual log shift
    lo_clip, hi_clip = ratio_clip
    board_records = []
    for (fam, board), n_frames in sorted(board_frames.items()):
        counts = board_counts[(fam, board)]
        base_rate = np.maximum(line_rates[fam], 1e-12)
        board_rate = (counts + board_pseudo * base_rate) / (n_frames + board_pseudo)
        ratio = np.clip(board_rate / base_rate, lo_clip, hi_clip)
        board_records.append(
            {
                "family": fam,
                "board": board,
                "frames": int(n_frames),
                "counts": [int(x) for x in counts],
                "log_residual": [float(x) for x in np.log(ratio)],
            }
        )

    # 3. Lateral 3-bin spatial prior (bin widths: 0.25 / 0.50 / 0.25)
    bin_widths = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    spatial_log_shift = np.zeros((3, n_cls, 3), dtype=np.float64)
    for fam in range(3):
        if fam == 1:
            # Keep H-line neutral because cropped slices do not share full-plate lateral coordinates
            continue
        for c in range(n_cls):
            total_c = float(spatial_counts[fam, c].sum())
            expected = bin_widths * (total_c + spatial_pseudo)
            observed = spatial_counts[fam, c] + spatial_pseudo * bin_widths
            ratio = np.clip(observed / np.maximum(expected, 1e-12), lo_clip, hi_clip)
            spatial_log_shift[fam, c] = 0.5 * np.log(ratio)

    return {
        "names": list(DEFECT_CLASSES),
        "line_log_weights": line_log_weights.tolist(),
        "board_family_rates": line_rates.tolist(),
        "board_disabled": sorted(BOARD_PRIOR_EXCLUDED_CLASSES),
        "board_pseudo": board_pseudo,
        "board_ratio_clip": list(ratio_clip),
        "neighbor_window": 50,
        "neighbor_strength": 0.5,
        "board": board_records,
        "spatial_log_shift": spatial_log_shift.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit empirical-Bayes prior calibration tables from training COCO JSON.")
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--folds-json", type=Path, default=None, help="Optional folds JSON to exclude a validation fold.")
    parser.add_argument("--exclude-fold", type=int, default=None)
    args = parser.parse_args()

    source = json.loads(args.source_json.read_text(encoding="utf-8"))
    exclude_stems: set[str] = set()
    if args.folds_json is not None and args.exclude_fold is not None:
        folds = json.loads(args.folds_json.read_text(encoding="utf-8"))["val_of_coil"]
        exclude_stems = {stem for stem, f in folds.items() if f == args.exclude_fold}

    priors = fit_empirical_bayes_priors(source, exclude_stems=exclude_stems)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Fitted priors across {len(priors['board'])} boards -> {args.out_json}")


if __name__ == "__main__":
    main()
