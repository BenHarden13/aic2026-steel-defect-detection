"""Orthogonal Model Soups / SWA checkpoint weight averaging.

Given N checkpoints trained from the same pretrained initialization (same
architecture and positional encoding grid) along complementary training
trajectories — e.g., [v9C2 ep8 (photometric), v9E2 ep8 (class-weighted),
v9A ep5 (high-recall anchor)] — averages all floating-point parameters into a
single inference checkpoint with zero extra runtime overhead.

Empirical finding from this project:
- Recall of a uniform soup approximates `max(R_i)` rather than `mean(R_i)`,
  making an explicit high-recall anchor critical.
- Adding a correlated / same-lineage 4th member dilutes the high-recall anchor
  from 1/3 to 1/4 and degrades both Recall and mAP.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

STATE_DICT_KEYS = ("model", "model_state_dict", "state_dict", "ema")


def extract_state_dict(checkpoint: Any) -> dict[str, Any]:
    """Locate the parameter state_dict inside common PyTorch / Lightning checkpoint layouts."""
    if isinstance(checkpoint, dict):
        for key in STATE_DICT_KEYS:
            if isinstance(checkpoint.get(key), dict):
                return checkpoint[key]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint object type: {type(checkpoint).__name__}")
    return checkpoint


def average_state_dicts(
    states: list[dict[str, Any]],
    weights: list[float] | None = None,
) -> tuple[dict[str, Any], int]:
    """Average compatible state_dicts in float32 while preserving each tensor's original dtype."""
    if len(states) < 2:
        raise ValueError("At least two state_dicts are required for weight averaging.")

    if weights is None:
        norm_weights = [1.0 / len(states)] * len(states)
    else:
        if len(weights) != len(states) or any(w <= 0 for w in weights):
            raise ValueError("Weights must be positive and match the number of checkpoints.")
        total = float(sum(weights))
        norm_weights = [float(w) / total for w in weights]

    reference = states[0]
    expected_keys = set(reference.keys())
    for idx, state in enumerate(states[1:], start=1):
        actual_keys = set(state.keys())
        if actual_keys != expected_keys:
            diff = sorted(actual_keys ^ expected_keys)
            raise ValueError(f"Checkpoint #{idx} key mismatch ({len(diff)} differing keys): {diff[:5]}")

    averaged: dict[str, Any] = {}
    changed_tensors = 0

    for name, ref_val in reference.items():
        if torch.is_tensor(ref_val) and ref_val.is_floating_point():
            acc = torch.zeros_like(ref_val, dtype=torch.float32)
            for w, state in zip(norm_weights, states):
                t = state[name]
                if t.shape != ref_val.shape:
                    raise ValueError(f"Tensor shape mismatch for {name!r}: {t.shape} vs {ref_val.shape}")
                acc.add_(t.float(), alpha=w)
            merged = acc.to(dtype=ref_val.dtype)
            rel_diff = (merged.float() - ref_val.float()).norm() / (ref_val.float().norm() + 1e-12)
            if rel_diff.item() > 1e-6:
                changed_tensors += 1
            averaged[name] = merged
        else:
            averaged[name] = ref_val

    return averaged, changed_tensors


def wrap_checkpoint_state(template_checkpoint: Any, merged_state: dict[str, Any]) -> tuple[Any, str | None]:
    """Place the averaged state_dict back into the template checkpoint container."""
    if isinstance(template_checkpoint, dict):
        output = dict(template_checkpoint)
        for key in STATE_DICT_KEYS:
            if key in output and isinstance(output[key], dict):
                output[key] = merged_state
                return output, key
    return merged_state, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Average compatible RF-DETR checkpoints (Model Soups / SWA).")
    parser.add_argument("--ckpts", required=True, help="Comma-separated paths to >=2 checkpoints.")
    parser.add_argument("--weights", default="", help="Optional comma-separated positive weights (default: uniform).")
    parser.add_argument("--out", type=Path, required=True, help="Output merged checkpoint path.")
    args = parser.parse_args()

    ckpt_paths = [Path(p.strip()) for p in args.ckpts.split(",") if p.strip()]
    if len(ckpt_paths) < 2:
        raise SystemExit("Provide at least two checkpoints via --ckpts.")

    weights = [float(x) for x in args.weights.split(",") if x.strip()] if args.weights else None
    checkpoints = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    states = [extract_state_dict(c) for c in checkpoints]

    merged, changed = average_state_dicts(states, weights=weights)
    if changed == 0:
        raise RuntimeError("Averaged weights are identical to checkpoint #0; check your input paths.")

    output_obj, container_key = wrap_checkpoint_state(checkpoints[0], merged)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_obj, args.out)
    print(
        f"Saved Model Soup ({len(ckpt_paths)} checkpoints, {len(merged)} tensors, "
        f"{changed} modified, key={container_key or '<root>'}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
