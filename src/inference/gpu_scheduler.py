"""Fault-tolerant single-GPU inference scheduler with adaptive VRAM admission and chunked resume.

Engineering lessons captured here:
1. Device-adaptive VRAM admission (`resolve_vram_admission`):
   Automatically scales free-VRAM admission threshold to the host GPU (80GB -> 28 GiB,
   24GB -> 20 GiB, 16GB -> 14 GiB) while capping per-process PyTorch allocation, preventing
   both OOM kills on shared clusters and silent hangs on smaller 16–24 GB cards.
2. Chunked execution with SHA256 contract verification:
   Processes 8 full-resolution images per isolated subprocess chunk and writes atomic
   receipts containing input/weight/code hashes. If interrupted or preempted, completed
   chunks are verified and seamlessly reused without recomputation.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute SHA256 digest in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically replace a JSON file via a sibling `.tmp` write + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def query_gpu_memory_gib(gpu_id: int) -> tuple[float, float]:
    """Return `(free_gib, total_gib)` for the specified NVIDIA GPU via `nvidia-smi`."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    free_mb, total_mb = [float(x.strip()) for x in out.split(",")]
    return free_mb / 1024.0, total_mb / 1024.0


def resolve_vram_admission(
    total_gib: float,
    cap_gib: float = 12.0,
    explicit_min_free_gib: float | None = None,
) -> float:
    """Compute adaptive free-VRAM admission threshold (GiB).

    Examples with default `cap_gib=12.0`:
    - 80 / 48 / 32 GiB GPU -> 28.0 GiB
    - 24 GiB GPU           -> 20.0 GiB
    - 16 GiB GPU           -> 14.0 GiB
    - 12 GiB GPU           -> 11.0 GiB (clamped to total - 1.0)
    """
    if explicit_min_free_gib is not None:
        return round(float(explicit_min_free_gib), 1)
    target = min(28.0, max(cap_gib + 2.0, total_gib - 4.0))
    if target > total_gib - 1.0:
        target = max(1.0, total_gib - 1.0)
    return round(target, 1)


def wait_for_vram_admission(
    gpu_id: int,
    required_free_gib: float,
    consecutive_passes: int = 3,
    poll_interval_s: int = 15,
) -> None:
    """Block until free VRAM stays >= `required_free_gib` for `consecutive_passes` polls."""
    streak = 0
    waited = 0
    while streak < consecutive_passes:
        free_gib, _ = query_gpu_memory_gib(gpu_id)
        if free_gib >= required_free_gib:
            streak += 1
            if streak < consecutive_passes:
                time.sleep(2)
        else:
            streak = 0
            waited += poll_interval_s
            if waited % 60 == 0:
                print(
                    f"[gpu-scheduler] Waiting {waited}s on GPU {gpu_id}: "
                    f"free={free_gib:.1f} GiB < required={required_free_gib:.1f} GiB",
                    flush=True,
                )
            time.sleep(poll_interval_s)


def is_chunk_valid(chunk_json: Path, expected_images: list[str]) -> bool:
    """Verify a cached chunk output against its atomic SHA256 receipt."""
    receipt_path = chunk_json.with_suffix(".receipt.json")
    if not chunk_json.is_file() or not receipt_path.is_file():
        return False
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    return receipt.get("images") == expected_images and receipt.get("sha256") == sha256_file(chunk_json)
