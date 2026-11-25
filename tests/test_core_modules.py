"""CPU-only unit tests verifying core algorithmic & mathematical invariants.

Run without GPU or private competition data:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import random
import unittest

import numpy as np
import torch
from PIL import Image

from src.constants import CLASS_TO_IDX, DEFECT_CLASSES
from src.data.build_tiles import keep_box_in_tile, sliding_starts, stratify_empty_tiles
from src.data.parse_voc import build_board_grouped_folds, extract_board_id
from src.inference.gpu_scheduler import resolve_vram_admission
from src.inference.native_query_expand import keep_extra_foreground_maxima, select_novel_native_candidates
from src.inference.sliding_window import invert_box_transform, vectorized_gaussian_soft_nms
from src.postprocess.calibration import (
    calibrate_head_score,
    compute_image_calibration_factors,
    long_window_guarded_decay,
    touches_internal_tile_edge,
)
from src.postprocess.coord_consensus import consensus_vote_box, stream_json_array
from src.postprocess.fit_priors import fit_empirical_bayes_priors
from src.training.model_soup import average_state_dicts, extract_state_dict, wrap_checkpoint_state
from src.training.photometric import online_photometric_jitter


def _scalar_reference_soft_nms(boxes, scores, sigma=0.5, min_score=1e-4):
    """Reference scalar Gaussian Soft-NMS loop used to verify vectorized parity."""
    n = len(boxes)
    if n == 0:
        return []
    b = [list(map(float, row)) for row in boxes]
    s = [float(v) for v in scores]
    alive = [True] * n
    kept = []

    def iou(a, c):
        ix1, iy1 = max(a[0], c[0]), max(a[1], c[1])
        ix2, iy2 = min(a[2], c[2]), min(a[3], c[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter
        return inter / ua if ua > 0 else 0.0

    while True:
        cands = [i for i in range(n) if alive[i]]
        if not cands:
            break
        best = max(cands, key=lambda i: s[i])
        kept.append((b[best], s[best]))
        alive[best] = False
        for j in cands:
            if j == best:
                continue
            ov = iou(b[best], b[j])
            if ov > 0.0:
                s[j] *= float(np.exp(-(ov * ov) / sigma))
                if s[j] < min_score:
                    alive[j] = False
    return kept


class TestCoreModules(unittest.TestCase):
    def test_sliding_starts_and_edge_truncation_rules(self):
        self.assertEqual(sliding_starts(4096, tile=1024, stride=768), [0, 768, 1536, 2304, 3072])
        self.assertEqual(sliding_starts(800, tile=1024, stride=768), [0])

        # Box fully inside tile -> kept with reason 'center_in'
        ok_full, _, reason_full = keep_box_in_tile([900, 100, 100, 600], "zonglie", tx=0, ty=0)
        self.assertTrue(ok_full)
        self.assertEqual(reason_full, "center_in")

        # Elongated crack crossing bottom border: y in [600, 1400] -> visible 424px (53%), center at y=1000 (inside)
        ok_in, _, reason_in = keep_box_in_tile([100, 600, 40, 800], "zonglie", tx=0, ty=0)
        self.assertTrue(ok_in)
        self.assertEqual(reason_in, "center_in")

        # Center outside tile (center at y=1060 > 1024), visible y in [620, 1024] -> 404px >= 256px, ratio=404/880=0.459 >= 0.45
        ok_cross, _, reason_cross = keep_box_in_tile([100, 620, 40, 880], "zonglie", tx=0, ty=0)
        self.assertTrue(ok_cross)
        self.assertEqual(reason_cross, "elongated_cross")

        # Regular class with only 50% visibility must be dropped (< 0.70)
        ok_reg, _, _ = keep_box_in_tile([924, 100, 200, 200], "jieba", tx=0, ty=0)
        self.assertFalse(ok_reg)

    def test_board_grouped_folds_no_leakage(self):
        coco = {
            "images": [
                {"id": 1, "file_name": "C10001_V01_F001.jpg", "width": 4096, "height": 3000},
                {"id": 2, "file_name": "C10001_V02_F002.jpg", "width": 4096, "height": 3000},
                {"id": 3, "file_name": "00012345-Raw01-f_01.jpg", "width": 4096, "height": 3000},
                {"id": 4, "file_name": "00012345-Raw02-f_02.jpg", "width": 4096, "height": 3000},
            ]
        }
        self.assertEqual(extract_board_id("C10001_V01_F001"), "C10001")
        self.assertEqual(extract_board_id("00012345-Raw01-f_01"), "00012345")
        folds = build_board_grouped_folds(coco, num_folds=5)
        self.assertEqual(folds["C10001_V01_F001"], folds["C10001_V02_F002"])
        self.assertEqual(folds["00012345-Raw01-f_01"], folds["00012345-Raw02-f_02"])

    def test_stratified_empty_sampling(self):
        rng = random.Random(42)
        pos = {(1, 0, 0)}
        empties = [
            (1, 768, 0, 4096, 3000),   # near
            (1, 0, 1536, 4096, 3000),  # edge
            (1, 1536, 1536, 4096, 3000),  # plain
            (1, 2304, 1536, 4096, 3000),  # plain
        ]
        selected, stats = stratify_empty_tiles(empties, pos, neg_quota=3, rng=rng)
        self.assertEqual(len(selected), 3)
        self.assertEqual(stats, {"near": 1, "edge": 1, "plain": 2})

    def test_vectorized_soft_nms_exact_parity(self):
        rng = np.random.default_rng(2026)
        for seed_idx in range(3):
            n = 60
            x1 = rng.uniform(0, 200, size=n)
            y1 = rng.uniform(0, 200, size=n)
            x2 = x1 + rng.uniform(10, 80, size=n)
            y2 = y1 + rng.uniform(10, 80, size=n)
            boxes = np.stack([x1, y1, x2, y2], axis=1)
            scores = rng.uniform(0.01, 0.99, size=n)
            # Inject tied scores to verify tie-break determinism
            scores[5] = scores[0]
            scores[12] = scores[1]

            vec = vectorized_gaussian_soft_nms(boxes, scores, sigma=0.35 if seed_idx == 1 else 0.5, min_score=1e-4)
            ref = _scalar_reference_soft_nms(boxes, scores, sigma=0.35 if seed_idx == 1 else 0.5, min_score=1e-4)

            self.assertEqual(len(vec), len(ref))
            for (vb, vs), (rb, rs) in zip(vec, ref):
                np.testing.assert_allclose(vb, rb, rtol=0, atol=1e-12)
                self.assertAlmostEqual(vs, rs, places=12)

    def test_invert_box_transform_roundtrip(self):
        mapped = invert_box_transform(
            (100.0, 200.0, 300.0, 500.0),
            net_res=1152,
            slice_size=1024,
            x0=768,
            y0=0,
            hflip=True,
            vflip=False,
        )
        # hflip maps x [100, 300] -> [852, 1052], then * (1024/1152) + 768
        scale = 1024.0 / 1152.0
        np.testing.assert_allclose(mapped, [852 * scale + 768, 200 * scale, 1052 * scale + 768, 500 * scale])

    def test_model_soup_averaging_and_validation(self):
        ckpt1 = {"model": {"w": torch.tensor([1.0, 3.0], dtype=torch.float16), "step": torch.tensor(10)}}
        ckpt2 = {"model": {"w": torch.tensor([3.0, 5.0], dtype=torch.float16), "step": torch.tensor(20)}}
        merged, changed = average_state_dicts([extract_state_dict(ckpt1), extract_state_dict(ckpt2)])
        self.assertEqual(changed, 1)
        self.assertEqual(merged["w"].dtype, torch.float16)
        torch.testing.assert_close(merged["w"], torch.tensor([2.0, 4.0], dtype=torch.float16))
        self.assertEqual(int(merged["step"]), 10)  # non-float tensors preserved

        wrapped, key = wrap_checkpoint_state(ckpt1, merged)
        self.assertEqual(key, "model")
        self.assertIn("w", wrapped["model"])

        with self.assertRaises(ValueError):
            average_state_dicts([{"a": torch.ones(2)}, {"b": torch.ones(2)}])

    def test_online_photometric_jitter_shape_and_dtype(self):
        arr = np.full((64, 64, 3), 120, dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        out = online_photometric_jitter(img, rng=random.Random(7), np_rng=np.random.default_rng(7))
        self.assertEqual(out.size, (64, 64))
        self.assertEqual(out.mode, "RGB")

    def test_native_query_expansion_lossless_filter(self):
        # Background label 9 (score 0.9) must NOT suppress foreground class 2/3 (score 0.8);
        # equal-score foreground ties beyond prefix=1 are preserved.
        idx = keep_extra_foreground_maxima(
            scores=np.array([0.8, 0.8, 0.9, 0.7]),
            labels=np.array([2, 3, 9, 1]),
            boxes=np.array([[10, 20, 30, 40]] * 4),
            prefix=1,
        )
        self.assertEqual(idx.tolist(), [1])

        novel = select_novel_native_candidates(
            extra_cls=np.array([0, 1]),
            extra_boxes=np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 150.0, 150.0]]),
            extra_scores=np.array([0.02, 0.05]),
            base_raw_cls=np.array([0]),
            base_raw_boxes=np.array([[10.0, 10.0, 50.0, 50.0]]),
            base_raw_scores=np.array([0.80]),
            existing_cls=np.array([0]),
            existing_boxes=np.array([[10.0, 10.0, 50.0, 50.0]]),
            image_shape=(1000, 1000),
        )
        self.assertEqual(novel.tolist(), [1])

    def test_long_window_guarded_decay(self):
        zi = CLASS_TO_IDX["zonglie"]
        img = np.array([0, 0, 0])
        cls = np.array([zi, zi, zi])
        # Box 0: main fragment inside long box 2; Box 1: main high-score fragment NOT guarded by weak long box
        boxes = np.array([[10, 10, 50, 200], [10, 10, 50, 200], [0, 0, 60, 1200]], dtype=float)
        scores = np.array([0.4, 0.9, 0.3], dtype=float)
        is_lx = np.array([False, False, True])

        decayed = long_window_guarded_decay(img, cls, scores, boxes, is_lx, zonglie_idx=zi)
        self.assertAlmostEqual(decayed[0], 0.4 * 0.8)  # 0.3 >= 0.5 * 0.4 -> decayed
        self.assertAlmostEqual(decayed[1], 0.9)        # 0.3 < 0.5 * 0.9  -> protected!
        self.assertAlmostEqual(decayed[2], 0.3)

    def test_internal_tile_edge_detection(self):
        # Tile at x0=768, y0=0 inside a 4096x3000 image
        src = {"x0": 768, "y0": 0, "size": 1024, "valid_w": 1024, "valid_h": 1024}
        self.assertTrue(touches_internal_tile_edge([769, 200, 820, 400], src, img_h=3000, img_w=4096))
        # Touching true top image border (y0=0) is NOT an internal cut
        self.assertFalse(touches_internal_tile_edge([900, 1, 950, 200], src, img_h=3000, img_w=4096))

    def test_empirical_bayes_priors_and_neighbor_fallback(self):
        cats = [{"id": i + 1, "name": c} for i, c in enumerate(DEFECT_CLASSES)]
        coco = {
            "categories": cats,
            "images": [
                {"id": 1, "file_name": "C10010_V01_F01.jpg", "width": 4096, "height": 3000},
                {"id": 2, "file_name": "C10012_V01_F01.jpg", "width": 4096, "height": 3000},
                {"id": 3, "file_name": "00050001-Raw01-f_01.jpg", "width": 4096, "height": 3000},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 2, "bbox": [100, 100, 50, 300]},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [120, 200, 50, 300]},
                {"id": 3, "image_id": 2, "category_id": 3, "bbox": [2000, 500, 80, 80]},
                {"id": 4, "image_id": 3, "category_id": 1, "bbox": [500, 500, 60, 60]},
            ],
        }
        priors = fit_empirical_bayes_priors(coco)
        # Unseen board C10020 is within +/-50 of C10010 and C10012
        factors = compute_image_calibration_factors(priors, "C10020_V01_F01", img_width=4096)
        self.assertEqual(float(factors["board_residual"].sum()), 0.0)
        self.assertNotEqual(float(np.abs(factors["extra_shift"]).sum()), 0.0)
        # Excluded class gunyin (idx 0) must receive zero neighbor-board shift
        self.assertEqual(float(factors["extra_shift"][CLASS_TO_IDX["gunyin"]]), 0.0)

        cal = calibrate_head_score(0.5, CLASS_TO_IDX["huashang"], [100.0, 100.0, 150.0, 400.0], factors)
        self.assertGreater(cal, 0.0002)
        self.assertLess(cal, 1.0)

    def test_consensus_vote_and_streaming_json(self):
        ref = [100.0, 100.0, 200.0, 200.0]
        peer1 = np.array([[104.0, 100.0, 204.0, 200.0]])  # IoU ~ 0.92
        peer2 = np.array([[100.0, 104.0, 200.0, 204.0]])  # IoU ~ 0.92, peer IoU ~ 0.85
        voted = consensus_vote_box(ref, peer1, peer2, iou_threshold=0.70)
        self.assertIsNotNone(voted)
        np.testing.assert_allclose(voted, [101.0, 101.0, 201.0, 201.0])

        # Low-overlap peer must block refinement
        bad_peer = np.array([[180.0, 180.0, 280.0, 280.0]])
        self.assertIsNone(consensus_vote_box(ref, peer1, bad_peer, iou_threshold=0.70))

        # Streaming JSON array parser
        items = [{"image_id": f"img_{i}.jpg", "score": round(0.1 * i, 3)} for i in range(1, 6)]
        stream = io.StringIO(json.dumps(items))
        parsed = [obj for obj, _ in stream_json_array(stream, chunk_size=17)]
        self.assertEqual(parsed, items)

    def test_vram_admission_scaling(self):
        self.assertEqual(resolve_vram_admission(80.0, cap_gib=12.0), 28.0)
        self.assertEqual(resolve_vram_admission(24.0, cap_gib=12.0), 20.0)
        self.assertEqual(resolve_vram_admission(16.0, cap_gib=12.0), 14.0)
        self.assertEqual(resolve_vram_admission(12.0, cap_gib=12.0), 11.0)
        self.assertEqual(resolve_vram_admission(80.0, cap_gib=12.0, explicit_min_free_gib=18.0), 18.0)


if __name__ == "__main__":
    unittest.main()
