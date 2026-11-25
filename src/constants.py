"""Shared class taxonomy, multi-view sliding-window specs, and post-processing constants."""

# Canonical 9-class steel surface defect taxonomy (fixed label index order 0..8)
DEFECT_CLASSES = [
    "gunyin",        # 辊印 (roll mark / convex bump)
    "huashang",      # 划伤 (scratch)
    "jieba",         # 结疤 (scab / rolled-in skin)
    "jiaza",         # 夹杂 (inclusion)
    "mamianmakeng",  # 麻面麻坑 (pitting / orange peel)
    "yanghuatiepi",  # 氧化铁皮 (oxide scale)
    "yiwuyaru",      # 异物压入 (foreign object indentation)
    "zonglie",       # 纵裂 (longitudinal crack)
    "qilie",         # 气裂 (bubble / transverse crack — rarest class)
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(DEFECT_CLASSES)}

# Elongated defect classes requiring relaxed tile-truncation rules
ELONGATED_CLASSES = frozenset({"zonglie", "huashang", "qilie"})

# Four serialized inference views using a single fixed checkpoint:
#   view_name -> (slice_size, overlap, net_resolution, hflip_tta, vflip_tta)
INFERENCE_VIEWS = {
    "main":    (1024, 256, 1152, True,  False),  # Local detail + hflip TTA
    "long":    (2048, 512, 2048, False, False),  # 1.0x scale-matched long context for cracks
    "res1280": (1024, 256, 1280, True,  False),  # Higher-resolution peer view
    "vflip":   (1024, 256, 1152, False, True),   # Vertical-flip peer view
}

# Source-aware tile-boundary fragment suppression decay factors
EDGE_FRAGMENT_FACTORS = {
    "huashang": 0.2,
    "zonglie":  0.8,
    "jieba":    0.8,
    "yiwuyaru": 0.8,
}

# Classes benefiting from tighter Gaussian Soft-NMS decay (sigma=0.35 vs default 0.50)
TIGHT_SIGMA_CLASSES = frozenset({"yanghuatiepi", "yiwuyaru"})

# Weak classes participating in cross-view consensus coordinate refinement
COORD_CONSENSUS_CLASSES = frozenset({"jieba", "yiwuyaru", "huashang", "zonglie"})

# Classes excluded from per-board residual calibration (high memorization / over-conditioning risk)
BOARD_PRIOR_EXCLUDED_CLASSES = frozenset({"gunyin", "yanghuatiepi"})
