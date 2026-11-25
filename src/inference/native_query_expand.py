"""Native DETR query-pair expansion for recall recovery without altering model weights.

Background:
RF-DETR's decoder outputs 300 queries x 10 class logits = 3000 (query, class) pairs,
but its default `PostProcess.forward` truncates to `num_select=300`. Rare or faint
defects occasionally rank beyond #300 inside crowded sliding windows even though the
network already predicted a valid box geometry.

Method:
1. During the exact same main-view forward pass, expand `num_select` from 300 -> 3000
   and assert that the top-300 prefix is bit-identical to the default output.
2. Apply a lossless per-geometry foreground argmax filter (`keep_extra_foreground_maxima`):
   for each exact bounding box, keep only the highest-scoring foreground class(es)
   outside the original top-300 prefix (background class index 9 never suppresses foreground).
3. Deduplicate across windows against already-emitted main/tail boxes and map scores
   strictly below the existing minimum score so head ranking (mAP) is completely unaffected.
"""

from __future__ import annotations

import numpy as np


def keep_extra_foreground_maxima(
    scores: np.ndarray,
    labels: np.ndarray,
    boxes: np.ndarray,
    prefix: int = 300,
    num_fg_classes: int = 9,
) -> np.ndarray:
    """Return indices beyond `prefix` that achieve the per-geometry foreground maximum score."""
    s = np.asarray(scores)
    c = np.asarray(labels)
    b = np.asarray(boxes)

    fg_idx = np.flatnonzero((c >= 0) & (c < num_fg_classes))
    if fg_idx.size == 0:
        return np.empty(0, dtype=np.int64)

    _, group = np.unique(b[fg_idx], axis=0, return_inverse=True)
    max_per_group = np.full(int(group.max()) + 1, -np.inf, dtype=np.float64)
    np.maximum.at(max_per_group, group, s[fg_idx])

    keep_mask = (fg_idx >= prefix) & (s[fg_idx] == max_per_group[group])
    return fg_idx[keep_mask]


def select_novel_native_candidates(
    extra_cls: np.ndarray,
    extra_boxes: np.ndarray,
    extra_scores: np.ndarray,
    base_raw_cls: np.ndarray,
    base_raw_boxes: np.ndarray,
    base_raw_scores: np.ndarray,
    existing_cls: np.ndarray,
    existing_boxes: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Filter expanded native candidates against base raw predictions and existing outputs.

    Clips boxes to image bounds, retains only the global foreground winner for each
    quantized 0.01-px geometry, and removes any `(cls, box)` already present in the
    existing submission.
    """
    h, w = image_shape
    rb = np.asarray(base_raw_boxes, dtype=np.float64).copy()
    rb[:, [0, 2]] = np.clip(rb[:, [0, 2]], 0.0, w)
    rb[:, [1, 3]] = np.clip(rb[:, [1, 3]], 0.0, h)
    rb = np.round(rb, 2)
    valid_base = ((rb[:, 2:] - rb[:, :2]) > 1.0).all(axis=1)
    rb = rb[valid_base]
    rs = np.asarray(base_raw_scores, dtype=np.float64)[valid_base]

    eb = np.asarray(extra_boxes, dtype=np.float64).copy()
    eb[:, [0, 2]] = np.clip(eb[:, [0, 2]], 0.0, w)
    eb[:, [1, 3]] = np.clip(eb[:, [1, 3]], 0.0, h)
    eb = np.round(eb, 2)

    all_boxes = np.concatenate([rb, eb], axis=0)
    all_scores = np.concatenate([rs, np.asarray(extra_scores, dtype=np.float64)], axis=0)

    _, group = np.unique(np.rint(all_boxes * 100.0).astype(np.int64), axis=0, return_inverse=True)
    order = np.lexsort((-all_scores, group))
    is_first = np.r_[True, np.diff(group[order]) != 0]
    winners = order[is_first]
    extra_winners = winners[winners >= len(rb)] - len(rb)

    existing_keys = {
        (int(c), *np.rint(np.asarray(box, dtype=np.float64) * 100.0).astype(np.int64))
        for c, box in zip(existing_cls, existing_boxes)
    }

    novel = [
        int(idx)
        for idx in extra_winners
        if (int(extra_cls[idx]), *np.rint(eb[idx] * 100.0).astype(np.int64)) not in existing_keys
    ]
    return np.asarray(novel, dtype=np.int64)


def install_native_expansion_patch(num_fg_classes: int = 9, expanded_select: int = 3000):
    """Monkey-patch RF-DETR's `PostProcess.forward` to emit lossless expanded foreground pairs."""
    import torch
    from rfdetr.models.postprocess import PostProcess

    original_forward = PostProcess.forward

    @torch.no_grad()
    def compact_expanded_forward(self, outputs, target_sizes, score_threshold=None):
        assert outputs["pred_logits"].shape[-2:] == (300, num_fg_classes + 1)
        assert self.num_select == 300
        base_out = original_forward(self, outputs, target_sizes, score_threshold)
        self.num_select = expanded_select
        try:
            full_out = original_forward(self, outputs, target_sizes, score_threshold)
        finally:
            self.num_select = 300

        compact_results = []
        for base_item, full_item in zip(base_out, full_out):
            for key in ("scores", "labels", "boxes"):
                assert torch.equal(base_item[key], full_item[key][:300]), f"Top-300 mismatch on {key}"
            keep_idx = keep_extra_foreground_maxima(
                full_item["scores"].cpu().numpy(),
                full_item["labels"].cpu().numpy(),
                full_item["boxes"].cpu().numpy(),
                prefix=300,
                num_fg_classes=num_fg_classes,
            )
            idx_tensor = torch.as_tensor(keep_idx, device=full_item["scores"].device, dtype=torch.long)
            compact_results.append({k: v[idx_tensor] for k, v in full_item.items()})
        return compact_results

    PostProcess.forward = compact_expanded_forward
    return original_forward
