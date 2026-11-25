"""Parse PASCAL VOC XML annotations directly from full-resolution source images.

Design rationale:
- Uses the XML filename stem as the single source of truth rather than trusting
  potentially dirty `<filename>` tags inside XML files.
- Queries true image dimensions via Pillow (header-only, no full decode) and
  clamps bounding boxes to valid pixel bounds.
- Fails closed on any unrecognized defect label so taxonomy mismatches cannot
  silently corrupt training data.
- Provides deterministic coil/board-ID grouped K-fold splitting to prevent
  same-plate data leakage between training and local validation sets.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from src.constants import DEFECT_CLASSES

Image.MAX_IMAGE_PIXELS = None
CLASS_TO_COCO_ID = {name: i + 1 for i, name in enumerate(DEFECT_CLASSES)}


def extract_board_id(stem: str) -> str:
    """Extract coil/plate identifier prefix (e.g., 'C1234567' or numeric prefix)."""
    match = re.match(r"^(C\d+|\d+)", stem)
    if not match:
        raise ValueError(f"Unrecognized plate/board naming convention: {stem!r}")
    return match.group(1)


def parse_voc_directory(src_dir: Path, image_exts: tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> dict:
    """Convert a directory of full-resolution images + VOC XMLs into source-level COCO JSON."""
    images = []
    annotations = []
    class_counts: collections.Counter[str] = collections.Counter()
    ann_id = 1

    xml_files = sorted(src_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No VOC XML files found in {src_dir}")

    for xml_path in xml_files:
        stem = xml_path.stem
        img_path = next((src_dir / f"{stem}{ext}" for ext in image_exts if (src_dir / f"{stem}{ext}").is_file()), None)
        if img_path is None:
            continue

        root = ET.parse(xml_path).getroot()
        with Image.open(img_path) as im:
            width, height = im.size

        image_id = len(images) + 1
        images.append(
            {
                "id": image_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
                "board_id": extract_board_id(stem),
            }
        )

        for obj in root.iter("object"):
            name_node = obj.find("name")
            box_node = obj.find("bndbox")
            if name_node is None or box_node is None or not name_node.text:
                continue
            cls_name = name_node.text.strip()
            if cls_name not in CLASS_TO_COCO_ID:
                raise ValueError(f"Unknown defect class {cls_name!r} in {xml_path.name}; refusing to continue.")

            x1, y1, x2, y2 = (
                int(float(box_node.find(tag).text)) for tag in ("xmin", "ymin", "xmax", "ymax")
            )
            x1 = max(0, min(width, x1))
            y1 = max(0, min(height, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            w, h = x2 - x1, y2 - y1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": CLASS_TO_COCO_ID[cls_name],
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            class_counts[cls_name] += 1
            ann_id += 1

    categories = [{"id": CLASS_TO_COCO_ID[c], "name": c} for c in DEFECT_CLASSES]
    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "summary": {
            "num_images": len(images),
            "num_annotations": len(annotations),
            "class_counts": dict(class_counts),
        },
    }


def build_board_grouped_folds(coco_source: dict, num_folds: int = 5) -> dict[str, int]:
    """Assign each image stem to a fold deterministically grouped by plate/board ID.

    All frames from the same steel plate always land in the same fold so local
    validation faithfully measures cross-plate generalization.
    """
    board_to_fold: dict[str, int] = {}
    stem_to_fold: dict[str, int] = {}
    for im in coco_source["images"]:
        stem = Path(im["file_name"]).stem
        board = im.get("board_id") or extract_board_id(stem)
        if board not in board_to_fold:
            digest = hashlib.blake2b(board.encode("utf-8"), digest_size=8).digest()
            board_to_fold[board] = int.from_bytes(digest, "big") % num_folds
        stem_to_fold[stem] = board_to_fold[board]
    return stem_to_fold


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse VOC XMLs into source-level COCO JSON + board-grouped folds.")
    parser.add_argument("--src-dir", type=Path, required=True, help="Directory with source images and VOC XML files.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output source-level COCO JSON path.")
    parser.add_argument("--out-folds", type=Path, default=None, help="Optional output JSON for board-grouped K-fold split.")
    parser.add_argument("--num-folds", type=int, default=5)
    args = parser.parse_args()

    coco = parse_voc_directory(args.src_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json}: {coco['summary']}")

    if args.out_folds is not None:
        folds = {"val_of_coil": build_board_grouped_folds(coco, num_folds=args.num_folds)}
        args.out_folds.parent.mkdir(parents=True, exist_ok=True)
        args.out_folds.write_text(json.dumps(folds, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote board-grouped {args.num_folds}-fold split to {args.out_folds}")


if __name__ == "__main__":
    main()
