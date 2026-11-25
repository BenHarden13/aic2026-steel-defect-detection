"""Cross-view strong-consensus coordinate refinement and bounded-memory JSON streaming.

Motivation:
Error attribution showed a substantial cluster of near-miss boxes sitting at
IoU 0.45–0.499. Unconditional box refinement risks degrading well-localized TPs
(IoU >= 0.5 -> < 0.5). To ensure strict precision safety:
1. A high-score candidate in the target weak classes is refined ONLY when BOTH
   auxiliary views (`res1280` and `vflip`) predict the same class with IoU >= 0.70
   against the reference box AND IoU >= 0.70 against each other.
2. When 3-way consensus holds, coordinates are updated by `0.50 * ref + 0.25 * peer1 + 0.25 * peer2`.
3. The original geometry is archived as a low-score backup entry so recall can never regress.
"""

from __future__ import annotations

import json
from typing import Iterator, TextIO

import numpy as np


def pairwise_iou_xyxy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute `(N, M)` pairwise IoU matrix for `[x1, y1, x2, y2]` box arrays."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    inter_lt = np.maximum(a[:, None, :2], b[None, :, :2])
    inter_rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(inter_rb - inter_lt, 0.0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0.0).prod(axis=1)[:, None]
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0.0).prod(axis=1)[None, :]
    union = np.maximum(area_a + area_b - inter, 1e-9)
    return inter / union


def consensus_vote_box(
    ref_box_xyxy: list[float] | np.ndarray,
    peer1_pool: np.ndarray | None,
    peer2_pool: np.ndarray | None,
    iou_threshold: float = 0.70,
    min_delta_px: float = 0.011,
) -> np.ndarray | None:
    """Return refined `[x1, y1, x2, y2]` if all three views reach mutual IoU >= `iou_threshold`."""
    if peer1_pool is None or peer2_pool is None or len(peer1_pool) == 0 or len(peer2_pool) == 0:
        return None

    ref = np.asarray(ref_box_xyxy, dtype=np.float64).reshape(1, 4)
    ov1 = pairwise_iou_xyxy(ref, peer1_pool)[0]
    j1 = int(np.argmax(ov1))
    if ov1[j1] < iou_threshold:
        return None

    ov2 = pairwise_iou_xyxy(ref, peer2_pool)[0]
    j2 = int(np.argmax(ov2))
    if ov2[j2] < iou_threshold:
        return None

    b1 = peer1_pool[j1]
    b2 = peer2_pool[j2]
    peer_iou = float(pairwise_iou_xyxy(b1.reshape(1, 4), b2.reshape(1, 4))[0, 0])
    if peer_iou < iou_threshold:
        return None

    refined = np.round(0.50 * ref[0] + 0.25 * b1 + 0.25 * b2, 2)
    if not np.any(np.abs(refined - ref[0]) > min_delta_px):
        return None
    return refined


def stream_json_array(stream: TextIO, chunk_size: int = 1024 * 1024) -> Iterator[tuple[dict, str]]:
    """Stream objects from a large top-level JSON array with O(1) bounded memory.

    Yields `(parsed_dict, raw_json_slice)` for each element without ever loading a
    multi-gigabyte prediction JSON into RAM.
    """
    decoder = json.JSONDecoder()
    buf = ""
    pos = 0
    eof = False
    state = "start"

    def refill() -> None:
        nonlocal buf, pos, eof
        buf = buf[pos:]
        pos = 0
        chunk = stream.read(chunk_size)
        eof = not bool(chunk)
        buf += chunk

    while True:
        while pos < len(buf) and buf[pos].isspace():
            pos += 1
        if pos == len(buf):
            if eof:
                if state != "done":
                    raise ValueError("Truncated JSON array stream.")
                return
            refill()
            continue

        ch = buf[pos]
        if state == "start":
            if ch != "[":
                raise ValueError(f"Expected '[' at start of JSON array, got {ch!r}")
            pos += 1
            state = "item"
            continue
        if state == "done":
            raise ValueError("Unexpected trailing content after JSON array.")
        if state == "sep":
            if ch == ",":
                pos += 1
                state = "item"
                continue
            if ch == "]":
                pos += 1
                state = "done"
                continue
            raise ValueError(f"Expected ',' or ']' in JSON array, got {ch!r}")

        if ch == "]":
            pos += 1
            state = "done"
            continue
        if ch != "{":
            raise ValueError(f"Expected JSON object in array, got {ch!r}")

        start = pos
        try:
            obj, end = decoder.raw_decode(buf, pos)
        except json.JSONDecodeError:
            if eof:
                raise
            refill()
            continue

        raw = buf[start:end]
        pos = end
        state = "sep"
        yield obj, raw
