"""End-to-end serialized inference & 5-stage deterministic post-processing orchestrator.

Supports two operating modes from the exact same ranking model:
- Competition high-recall mode (`--deploy-threshold` omitted): retains full head +
  consensus backup + native recall tail matching the competition objective.
- Industrial deployment mode (`--deploy-threshold 0.35`, for example): emits only
  calibrated detections above the validated operating threshold for factory SLA.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.constants import (
    CLASS_TO_IDX,
    COORD_CONSENSUS_CLASSES,
    DEFECT_CLASSES,
    INFERENCE_VIEWS,
)
from src.inference.gpu_scheduler import atomic_write_json, query_gpu_memory_gib, resolve_vram_admission, sha256_file
from src.inference.sliding_window import run_sliding_window_inference
from src.postprocess.calibration import (
    apply_intra_image_relative_shaping,
    apply_logit_shift,
    calibrate_head_score,
    compute_image_calibration_factors,
    long_window_guarded_decay,
)
from src.postprocess.coord_consensus import consensus_vote_box
from src.postprocess.fit_priors import infer_line_family


def load_view_predictions(json_path: Path, stem_to_idx: dict[str, int]) -> dict[str, np.ndarray]:
    """Load a view's COCO-style prediction JSON into compact NumPy arrays (`xyxy` boxes)."""
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    img_ids, cls_ids, scores, boxes = [], [], [], []
    for r in rows:
        im_idx = stem_to_idx.get(Path(str(r["image_id"])).stem)
        c_idx = CLASS_TO_IDX.get(r["category_name"])
        if im_idx is None or c_idx is None:
            continue
        x, y, w, h = r["bbox"]
        if w <= 0 or h <= 0:
            continue
        img_ids.append(im_idx)
        cls_ids.append(c_idx)
        scores.append(float(r["score"]))
        boxes.append((x, y, x + w, y + h))
    return {
        "img": np.asarray(img_ids, dtype=np.int64),
        "cls": np.asarray(cls_ids, dtype=np.int64),
        "score": np.asarray(scores, dtype=np.float64),
        "box": np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
    }


def run_postprocess_pipeline(
    image_files: list[Path],
    views_dir: Path,
    priors_json: Path,
    out_zip: Path,
    deploy_threshold: float | None = None,
) -> dict:
    """Run deterministic post-processing across saved multi-view predictions and package ZIP."""
    priors = json.loads(priors_json.read_text(encoding="utf-8"))
    line_log_w = np.asarray(priors["line_log_weights"], dtype=np.float64)
    zonglie_idx = CLASS_TO_IDX["zonglie"]

    stem_to_idx = {p.stem: i for i, p in enumerate(image_files)}
    idx_to_name = {i: p.name for i, p in enumerate(image_files)}
    idx_to_stem = {i: p.stem for i, p in enumerate(image_files)}
    widths: dict[int, int] = {}
    for p in image_files:
        with Image.open(p) as im:
            widths[stem_to_idx[p.stem]] = im.width

    main = load_view_predictions(views_dir / "main" / "predictions.json", stem_to_idx)
    long_v = load_view_predictions(views_dir / "long" / "predictions.json", stem_to_idx)

    # Keep only elongated longitudinal-crack boxes (> 1024.5 px) from the 2048px long window
    long_side = np.max(long_v["box"][:, 2:] - long_v["box"][:, :2], axis=1)
    long_mask = (long_v["cls"] == zonglie_idx) & (long_side > 1024.5) & (long_v["score"] >= 1e-4)
    main_mask = main["score"] >= 1e-4

    img_ids = np.concatenate([main["img"][main_mask], long_v["img"][long_mask]])
    cls_ids = np.concatenate([main["cls"][main_mask], long_v["cls"][long_mask]])
    scores = np.concatenate([main["score"][main_mask], long_v["score"][long_mask]])
    boxes = np.concatenate([main["box"][main_mask], long_v["box"][long_mask]], axis=0)
    is_lx = np.r_[np.zeros(int(main_mask.sum()), dtype=bool), np.ones(int(long_mask.sum()), dtype=bool)]

    # Stage 1: Confidence-guarded longitudinal crack fragment decay
    scores = long_window_guarded_decay(img_ids, cls_ids, scores, boxes, is_lx, zonglie_idx)

    # Stage 2: Production-line log-prior calibration + longitudinal crack relative score shaping
    line_ids = np.asarray([infer_line_family(idx_to_stem[i]) for i in range(len(image_files))], dtype=np.int64)
    scores = apply_logit_shift(scores, 0.5 * line_log_w[cls_ids, line_ids[img_ids]])
    scores = apply_intra_image_relative_shaping(img_ids, cls_ids, scores, zonglie_idx, exponent=1.0)
    scores = scores + 0.0002

    # Stage 3: Per-board residual + neighbor-board fallback + 3-bin lateral spatial calibration
    cal_factors = {
        i: compute_image_calibration_factors(priors, idx_to_stem[i], widths[i], use_neighbor_fallback=True)
        for i in range(len(image_files))
    }

    # Stage 4: Build auxiliary view pools for strong-consensus coordinate refinement
    peer_pools: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    weak_cls_indices = {CLASS_TO_IDX[c] for c in COORD_CONSENSUS_CLASSES}
    for peer_name in ("res1280", "vflip"):
        peer_path = views_dir / peer_name / "predictions.json"
        pools: dict[tuple[int, int], list[list[float]]] = collections.defaultdict(list)
        if peer_path.is_file():
            pv = load_view_predictions(peer_path, stem_to_idx)
            keep = pv["score"] >= 0.10
            for im_i, c_i, box in zip(pv["img"][keep], pv["cls"][keep], pv["box"][keep]):
                if int(c_i) in weak_cls_indices:
                    pools[(int(im_i), int(c_i))].append(box.tolist())
        peer_pools[peer_name] = {k: np.asarray(v, dtype=np.float64) for k, v in pools.items()}

    # Stream final calibrated + consensus-refined records to compressed ZIP
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".partial.zip")
    digest = hashlib.sha256()
    backups: list[dict] = []
    emitted = 0
    refined_count = 0

    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9, allowZip64=True) as zf:
        with zf.open("submission.json", "w", force_zip64=True) as raw_dst, io.BufferedWriter(raw_dst, 1024 * 1024) as buf:
            buf.write(b"[")
            digest.update(b"[")

            for i in range(len(scores)):
                im_i = int(img_ids[i])
                c_i = int(cls_ids[i])
                box = [round(float(v), 2) for v in boxes[i]]
                sc = calibrate_head_score(float(scores[i]), c_i, box, cal_factors[im_i])

                if deploy_threshold is not None and sc < deploy_threshold:
                    continue

                if c_i in weak_cls_indices and sc >= 0.05:
                    new_box = consensus_vote_box(
                        box,
                        peer_pools["res1280"].get((im_i, c_i)),
                        peer_pools["vflip"].get((im_i, c_i)),
                    )
                    if new_box is not None:
                        if deploy_threshold is None:
                            backups.append(
                                {
                                    "image_id": idx_to_name[im_i],
                                    "category_name": DEFECT_CLASSES[c_i],
                                    "bbox": box,
                                    "score": 0.00005,
                                }
                            )
                        box = new_box.tolist()
                        refined_count += 1

                rec = {
                    "image_id": idx_to_name[im_i],
                    "category_name": DEFECT_CLASSES[c_i],
                    "bbox": box,
                    "score": round(sc, 10),
                }
                payload = (("," if emitted else "") + json.dumps(rec, separators=(",", ":"))).encode("utf-8")
                buf.write(payload)
                digest.update(payload)
                emitted += 1

            for rec in backups:
                payload = ("," + json.dumps(rec, separators=(",", ":"))).encode("utf-8")
                buf.write(payload)
                digest.update(payload)
                emitted += 1

            buf.write(b"]")
            digest.update(b"]")

    tmp_zip.replace(out_zip)
    return {
        "images": len(image_files),
        "rows": emitted,
        "coordinate_refined_rows": refined_count,
        "deploy_threshold": deploy_threshold,
        "payload_sha256": digest.hexdigest(),
        "zip_sha256": sha256_file(out_zip),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end serialized multi-view inference & post-processing.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cap-gib", type=float, default=12.0)
    parser.add_argument("--min-free-gib", type=float, default=None)
    parser.add_argument("--deploy-threshold", type=float, default=None, help="Optional industrial precision/recall threshold.")
    parser.add_argument("--plan", action="store_true", help="Print execution plan without running GPU inference.")
    args = parser.parse_args()

    image_files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not image_files:
        raise SystemExit(f"No images found in {args.images}")

    if args.plan:
        print(
            json.dumps(
                {
                    "images": len(image_files),
                    "gpu": args.gpu,
                    "views": INFERENCE_VIEWS,
                    "deploy_threshold": args.deploy_threshold,
                },
                indent=2,
            )
        )
        return

    _, total_gib = query_gpu_memory_gib(args.gpu)
    admission_gib = resolve_vram_admission(total_gib, cap_gib=args.cap_gib, explicit_min_free_gib=args.min_free_gib)
    print(f"[pipeline] GPU {args.gpu} total={total_gib:.1f} GiB -> admission={admission_gib:.1f} GiB")

    views_dir = args.out / "views"
    for view_name, (slice_sz, overlap, net_res, hf, vf) in INFERENCE_VIEWS.items():
        view_out = views_dir / view_name / "predictions.json"
        if not view_out.is_file():
            run_sliding_window_inference(
                weights=args.weights,
                img_dir=args.images,
                out_json=view_out,
                slice_size=slice_sz,
                overlap=overlap,
                resolution=net_res,
                hflip=hf,
                vflip=vf,
                dump_dir=(views_dir / view_name / "raw") if view_name == "main" else None,
                sidecar_dir=(views_dir / view_name / "sources") if view_name == "main" else None,
            )

    summary = run_postprocess_pipeline(
        image_files=image_files,
        views_dir=views_dir,
        priors_json=args.priors,
        out_zip=args.out / "package" / "submission.zip",
        deploy_threshold=args.deploy_threshold,
    )
    atomic_write_json(args.out / "package" / "result.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
