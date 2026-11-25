"""Build leak-free, scale-consistent 1024x1024 sliding-window tiles for RF-DETR training.

Key design choices:
1. Deployment-matched geometry: 1024x1024 windows with stride 768 (overlap 256),
   clamped to the right/bottom borders so no pixels are missed.
2. Class-aware edge truncation rules (`keep_box`):
   - Standard defects: visible area ratio >= 0.70 and box center inside tile.
   - Small defects (min side <= 32 px): visible ratio >= 0.60 and center inside.
   - Elongated defects (`zonglie`, `huashang`, `qilie`): visible ratio >= 0.45,
     OR even if the center falls outside the tile, retain when the visible segment
     along the major axis is >= 256 px (preserving meaningful crack structure).
3. Rare-class protection (`qilie`):
   - Guarantees at least one centered full-box tile for every rare-class GT.
   - Oversamples rare-class tiles 6x in the training split (paired with online
     augmentation so each epoch presents distinct photometric/spatial views).
4. Stratified negative sampling (65% positive / 35% empty):
   - Empty tiles are sampled across three strata: defect-adjacent (35%),
     plate-edge (15%), and plain background (50%) to balance hard-negative exposure.
5. Validation split uses the full natural grid (zero sampling) strictly isolated
   by plate/board ID.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageFile

from src.constants import DEFECT_CLASSES, ELONGATED_CLASSES

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

TILE_SIZE = 1024
TILE_STRIDE = 768
CLASS_TO_COCO_ID = {c: i + 1 for i, c in enumerate(DEFECT_CLASSES)}


def sliding_starts(length: int, tile: int = TILE_SIZE, stride: int = TILE_STRIDE) -> list[int]:
    """Compute window start offsets covering [0, length) with the last tile clamped to the edge."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def box_visibility_in_tile(
    box_xywh: Iterable[float],
    tx: int,
    ty: int,
    tw: int = TILE_SIZE,
    th: int = TILE_SIZE,
) -> tuple[float, bool, list[float]]:
    """Compute visible area ratio, center inclusion, and clipped local xywh inside tile (tx, ty)."""
    x, y, w, h = box_xywh
    x2, y2 = x + w, y + h
    ix1, iy1 = max(x, tx), max(y, ty)
    ix2, iy2 = min(x2, tx + tw), min(y2, ty + th)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    area = w * h
    vis_ratio = (iw * ih) / area if area > 0 else 0.0
    center_in = (tx <= x + w / 2.0 <= tx + tw) and (ty <= y + h / 2.0 <= ty + th)
    return vis_ratio, center_in, [ix1 - tx, iy1 - ty, iw, ih]


def keep_box_in_tile(
    box_xywh: Iterable[float],
    cls_name: str,
    tx: int,
    ty: int,
    tw: int = TILE_SIZE,
    th: int = TILE_SIZE,
) -> tuple[bool, list[float] | None, str]:
    """Decide whether a source GT box should be kept in a cropped tile."""
    x, y, w, h = box_xywh
    vis_ratio, center_in, clipped = box_visibility_in_tile((x, y, w, h), tx, ty, tw, th)
    is_small = min(w, h) <= 32.0
    if cls_name in ELONGATED_CLASSES:
        threshold = 0.45
    elif is_small:
        threshold = 0.60
    else:
        threshold = 0.70

    if vis_ratio < threshold:
        return False, None, f"vis<{threshold:.2f}"
    if center_in:
        return True, clipped, "center_in"
    if cls_name in ELONGATED_CLASSES and max(clipped[2], clipped[3]) >= 256.0:
        return True, clipped, "elongated_cross"
    return False, None, "center_out"


def stratify_empty_tiles(
    empty_keys: list[tuple[int, int, int, int, int]],
    pos_tiles: set[tuple[int, int, int]],
    neg_quota: int,
    rng: random.Random,
    tile: int = TILE_SIZE,
    stride: int = TILE_STRIDE,
) -> tuple[list[tuple[int, int, int, int, int]], dict[str, int]]:
    """Sample empty tiles across near-defect (35%), plate-edge (15%), and plain (50%) pools."""
    pos_by_img: dict[int, set[tuple[int, int]]] = collections.defaultdict(set)
    for img_id, px, py in pos_tiles:
        pos_by_img[img_id].add((px, py))

    near, edge, plain = [], [], []
    for key in empty_keys:
        img_id, tx, ty, width, height = key
        is_edge = tx == 0 or (tx + tile >= width)
        is_near = any(
            abs(tx - px) <= stride and abs(ty - py) <= stride
            for px, py in pos_by_img.get(img_id, ())
        )
        if is_near:
            near.append(key)
        elif is_edge:
            edge.append(key)
        else:
            plain.append(key)

    for pool in (near, edge, plain):
        rng.shuffle(pool)

    selected: list[tuple[int, int, int, int, int]] = []
    seen_ids: set[int] = set()
    for pool, frac in ((near, 0.35), (edge, 0.15), (plain, 0.50)):
        take_n = min(len(pool), round(neg_quota * frac))
        for item in pool[:take_n]:
            selected.append(item)
            seen_ids.add(id(item))

    # Backfill if any stratum is smaller than its target quota
    for pool in (near, edge, plain):
        for item in pool:
            if len(selected) >= neg_quota:
                break
            if id(item) not in seen_ids:
                selected.append(item)
                seen_ids.add(id(item))
        if len(selected) >= neg_quota:
            break

    stats = {"near": len(near), "edge": len(edge), "plain": len(plain)}
    return selected[:neg_quota], stats


def _crop_and_save_tile(job: tuple[str, int, int, str, int]) -> int:
    src_path, tx, ty, out_path, tile_size = job
    with Image.open(src_path) as im:
        gray = im if im.mode == "L" else im.convert("L")
        width, height = gray.size
        w = min(tile_size, width - tx)
        h = min(tile_size, height - ty)
        crop = gray.crop((tx, ty, tx + w, ty + h))
        if w < tile_size or h < tile_size:
            canvas = Image.new("L", (tile_size, tile_size))
            canvas.paste(crop, (0, 0))
            crop = canvas
        crop.save(out_path)
    return 1


def build_tiled_dataset(
    src_dir: Path,
    source_json: Path,
    folds_json: Path,
    out_dir: Path,
    val_fold: int = 0,
    rare_class: str = "qilie",
    rare_dup: int = 6,
    pos_ratio: float = 0.65,
    seed: int = 42,
    workers: int = 8,
) -> None:
    """Build RF-DETR compatible `train/` and `valid/` tiled datasets from source COCO JSON."""
    source = json.loads(source_json.read_text(encoding="utf-8"))
    folds = json.loads(folds_json.read_text(encoding="utf-8"))["val_of_coil"]
    cat_id_to_name = {c["id"]: c["name"] for c in source["categories"]}

    anns_by_img: dict[int, list[dict]] = collections.defaultdict(list)
    for ann in source["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    train_imgs = [im for im in source["images"] if folds.get(Path(im["file_name"]).stem) != val_fold]
    val_imgs = [im for im in source["images"] if folds.get(Path(im["file_name"]).stem) == val_fold]
    rng = random.Random(seed)

    def build_grid_coords(width: int, height: int) -> list[tuple[int, int]]:
        return [(tx, ty) for tx in sliding_starts(width) for ty in sliding_starts(height)]

    # --- Train split ---
    train_pos: dict[tuple[int, int, int], list[tuple[str, list[float]]]] = {}
    train_empty: list[tuple[int, int, int, int, int]] = []
    for im in train_imgs:
        w, h = im["width"], im["height"]
        grid = build_grid_coords(w, h)
        boxes = [(cat_id_to_name[a["category_id"]], a["bbox"]) for a in anns_by_img.get(im["id"], [])]

        for tx, ty in grid:
            kept = []
            for cls_name, bb in boxes:
                ok, cbox, _ = keep_box_in_tile(bb, cls_name, tx, ty)
                if ok and cbox is not None:
                    kept.append((cls_name, cbox))
            if kept:
                train_pos[(im["id"], tx, ty)] = kept
            else:
                train_empty.append((im["id"], tx, ty, w, h))

        # Guarantee at least one centered full-box tile for every rare-class GT
        for cls_name, bb in boxes:
            if cls_name != rare_class:
                continue
            bx, by, bw, bh = bb
            already_whole = any(
                ok
                and cbox is not None
                and abs(cbox[0] + tx - bx) < 0.5
                and abs(cbox[1] + ty - by) < 0.5
                and abs(cbox[2] - bw) < 0.5
                and abs(cbox[3] - bh) < 0.5
                for tx, ty in grid
                for ok, cbox, _ in [keep_box_in_tile(bb, cls_name, tx, ty)]
            )
            if already_whole:
                continue
            tx = max(0, min(w - TILE_SIZE, int(bx + bw / 2.0) - TILE_SIZE // 2))
            ty = max(0, min(h - TILE_SIZE, int(by + bh / 2.0) - TILE_SIZE // 2))
            kept = []
            for c2, b2 in boxes:
                ok, cbox, _ = keep_box_in_tile(b2, c2, tx, ty)
                if ok and cbox is not None:
                    kept.append((c2, cbox))
                elif c2 == rare_class:
                    ix1, iy1 = max(b2[0], tx), max(b2[1], ty)
                    ix2, iy2 = min(b2[0] + b2[2], tx + TILE_SIZE), min(b2[1] + b2[3], ty + TILE_SIZE)
                    if ix2 > ix1 and iy2 > iy1:
                        kept.append((c2, [ix1 - tx, iy1 - ty, ix2 - ix1, iy2 - iy1]))
            if kept:
                train_pos[(im["id"], tx, ty)] = kept

    neg_quota = round(len(train_pos) * (1.0 - pos_ratio) / pos_ratio)
    selected_empties, strata = stratify_empty_tiles(train_empty, set(train_pos), neg_quota, rng)
    train_empty_keys = [(img_id, tx, ty) for img_id, tx, ty, _, _ in selected_empties]
    print(f"[train] pos_tiles={len(train_pos)}, empty_tiles={len(train_empty_keys)}, strata={strata}")

    # --- Valid split (full natural grid, zero sampling) ---
    val_pos: dict[tuple[int, int, int], list[tuple[str, list[float]]]] = {}
    val_empty_keys: list[tuple[int, int, int]] = []
    for im in val_imgs:
        w, h = im["width"], im["height"]
        for tx, ty in build_grid_coords(w, h):
            kept = []
            for ann in anns_by_img.get(im["id"], []):
                cls_name = cat_id_to_name[ann["category_id"]]
                ok, cbox, _ = keep_box_in_tile(ann["bbox"], cls_name, tx, ty)
                if ok and cbox is not None:
                    kept.append((cls_name, cbox))
            if kept:
                val_pos[(im["id"], tx, ty)] = kept
            else:
                val_empty_keys.append((im["id"], tx, ty))
    print(f"[valid] pos_tiles={len(val_pos)}, empty_tiles={len(val_empty_keys)}")

    def export_split(
        split_name: str,
        pos_dict: dict[tuple[int, int, int], list[tuple[str, list[float]]]],
        empty_list: list[tuple[int, int, int]],
        img_records: list[dict],
    ) -> None:
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        id_to_im = {im["id"]: im for im in img_records}
        all_keys = sorted(pos_dict) + sorted(empty_list)

        jobs = []
        coco_images = []
        coco_anns = []
        next_img_id = 1
        next_ann_id = 1

        for img_id, tx, ty in all_keys:
            src_name = id_to_im[img_id]["file_name"]
            stem = Path(src_name).stem
            boxes = pos_dict.get((img_id, tx, ty), [])
            n_copies = rare_dup if (split_name == "train" and any(c == rare_class for c, _ in boxes)) else 1

            for copy_idx in range(n_copies):
                suffix = f"_dup{copy_idx}" if copy_idx > 0 else ""
                tile_name = f"{stem}_s{TILE_SIZE}_{tx}_{ty}{suffix}.png"
                jobs.append((str(src_dir / src_name), tx, ty, str(split_dir / tile_name), TILE_SIZE))

                # Distinct image_id per oversampled copy prevents COCO index collapse!
                coco_images.append(
                    {
                        "id": next_img_id,
                        "file_name": tile_name,
                        "width": TILE_SIZE,
                        "height": TILE_SIZE,
                    }
                )
                for cls_name, cbox in boxes:
                    coco_anns.append(
                        {
                            "id": next_ann_id,
                            "image_id": next_img_id,
                            "category_id": CLASS_TO_COCO_ID[cls_name],
                            "bbox": [round(v, 2) for v in cbox],
                            "area": round(cbox[2] * cbox[3], 2),
                            "iscrowd": 0,
                        }
                    )
                    next_ann_id += 1
                next_img_id += 1

        with Pool(processes=workers) as pool:
            pool.map(_crop_and_save_tile, jobs)

        coco_doc = {
            "images": coco_images,
            "annotations": coco_anns,
            "categories": [{"id": CLASS_TO_COCO_ID[c], "name": c} for c in DEFECT_CLASSES],
        }
        (split_dir / "_annotations.coco.json").write_text(
            json.dumps(coco_doc, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[{split_name}] wrote {len(coco_images)} tiles and {len(coco_anns)} annotations.")

    export_split("train", train_pos, train_empty_keys, train_imgs)
    export_split("valid", val_pos, val_empty_keys, val_imgs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tiled 1024x1024 RF-DETR dataset with board isolation.")
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--folds-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    build_tiled_dataset(
        src_dir=args.src_dir,
        source_json=args.source_json,
        folds_json=args.folds_json,
        out_dir=args.out_dir,
        val_fold=args.val_fold,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
