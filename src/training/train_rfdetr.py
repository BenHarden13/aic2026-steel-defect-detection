"""Unified RF-DETR Large training entrypoint for orthogonal Model Soup branches.

Supports three reproducible configurations stored under `configs/`:
- `v9A` (configs/rfdetr_large_v9A.json): Baseline Cosine + symmetric multi-scale (high-recall anchor)
- `v9C2` (configs/rfdetr_large_v9C2.json): + Online mild photometric jitter (dark/low-contrast domain shift)
- `v9E2` (configs/rfdetr_large_v9E2.json): + Per-class weighted IA-BCE (weak-class mAP focus)

Default behavior is dry-run (`--execute` is required to launch GPU training) so
active hyperparameters, resolution divisibility, and hooks are always self-verified
before committing GPU hours.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.training.photometric import install_class_weight_hook, install_photometric_hook

CONFIG_MAP = {
    "v9A": "rfdetr_large_v9A.json",
    "v9C2": "rfdetr_large_v9C2.json",
    "v9E2": "rfdetr_large_v9E2.json",
}


def validate_resolution(resolution: int, patch_size: int = 16, num_windows: int = 2) -> None:
    """Fail closed if resolution violates RF-DETR's `patch_size * num_windows` divisibility."""
    divisor = patch_size * num_windows
    if resolution % divisor != 0:
        raise ValueError(
            f"Resolution {resolution} must be divisible by patch_size*num_windows={divisor}."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=sorted(CONFIG_MAP), required=True, help="Preset branch config.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Tiled RF-DETR dataset directory.")
    parser.add_argument("--pretrained", type=Path, required=True, help="Pretrained rf-detr-large checkpoint.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Training output directory.")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES id.")
    parser.add_argument("--execute", action="store_true", help="Actually start training (omit for dry-run plan).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = repo_root / "configs" / CONFIG_MAP[args.config]
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    model_cfg = cfg["model_config"]
    train_cfg = dict(cfg["train_config"])
    hooks = cfg.get("hooks", {})

    resolution = int(model_cfg["resolution"])
    validate_resolution(resolution, model_cfg["patch_size"], model_cfg["num_windows"])

    # Fail-closed guard against the cross-architecture scale trap:
    # RF-DETR relies on symmetric multi-scale training for PE resolution robustness.
    assert train_cfg["multi_scale"] and train_cfg["expanded_scales"], (
        "RF-DETR requires multi_scale=True and expanded_scales=True."
    )

    train_cfg["dataset_dir"] = str(args.data_dir.resolve())
    train_cfg["output_dir"] = str(args.out_dir.resolve())

    plan = {
        "preset": args.config,
        "config_file": str(cfg_path.name),
        "resolution": resolution,
        "hooks": hooks,
        "selected_epoch_for_soup": cfg.get("selected_epoch_for_soup"),
        "train_config": train_cfg,
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False))

    if not args.execute:
        print("\n[dry-run] Pass --execute to launch GPU training.")
        return

    if not args.pretrained.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {args.pretrained}")
    if not (args.data_dir / "train" / "_annotations.coco.json").is_file():
        raise FileNotFoundError(f"Expected COCO annotations under {args.data_dir / 'train'}")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if hooks.get("PHOTO_AUG"):
        install_photometric_hook()
    if hooks.get("CLS_W"):
        install_class_weight_hook(hooks["CLS_W"])

    from rfdetr import RFDETRLarge

    model = RFDETRLarge(pretrain_weights=str(args.pretrained.resolve()), resolution=resolution)
    model.train(**train_cfg)


if __name__ == "__main__":
    main()
