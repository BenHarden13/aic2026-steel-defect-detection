<div align="center">

# SteelScale-DETR

**Scale-Aligned RF-DETR & Orthogonal Model Soups for Ultra-High-Resolution (4096 × 3000) Steel Surface Defect Detection**

**8th Global Campus AI Algorithm Elite Competition (AIC 2026) · Industrial Track (AI + Steel)**  
**National 2nd Prize · Provincial 1st Prize**

[![Tests](https://img.shields.io/badge/Unit_Tests-13%2F13_Passing-059669)](tests/test_core_modules.py)
[![National Award](https://img.shields.io/badge/AIC_2026-National_2nd_Prize-B45309)](https://github.com/BenHarden13/aic2026-steel-defect-detection)
[![Provincial Award](https://img.shields.io/badge/Regional-Provincial_1st_Prize-1D4ED8)](https://github.com/BenHarden13/aic2026-steel-defect-detection)
[![Semi-Final](https://img.shields.io/badge/Semi--Final-71.87_(R_99.03%25)-047857)](#results--ablations)
[![License](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

[简体中文](README.md) · **English** · [Technical Deep Dive (ZH)](docs/technical_deep_dive.md) · [Engineering Notes (ZH)](docs/engineering_reliability.md)

<br/>

<img src="assets/hero_evolution.png" width="96%" alt="Single-Variable Leaderboard Trajectory and Recall vs mAP Decoupling">

*Single frozen RF-DETR Large checkpoint across 17 controlled single-variable milestones: official semi-final score **66.65 → 71.87** (Recall **99.03%**, mAP@0.5 **62.23%**, missed defects **83 → 13**). Red crosses mark two controlled negative ablations.*

</div>

---

## TL;DR

Detecting surface defects on **4096 × 3000** grayscale line-scan steel plates (9 classes spanning 15 px micro-scabs to 2000+ px full-plate longitudinal cracks, under cross-line domain shift and a strict single-model inference rule) is rarely solved by simply swapping backbones. Through quantitative error attribution and controlled single-variable ablations, we found three primary levers that drove **+5.22 points** on the official hidden semi-final test set:

1. **Geometry & Scale Alignment Dominate the Recall Ceiling**: Computing the closed-form single-window IoU upper bound $\text{IoU}_{\max}(L; S) = \min(L, S) / L$ revealed that longitudinal cracks longer than 2048 px are **structurally unmatchable ($\text{IoU}_{\max} < 0.50$)** under 1024 px sliding windows. Adding a 2048 px long-context view and fixing a hidden **0.5625× out-of-distribution scale mismatch** (`slice 2048 → res 1152`) to 1.0× native input (`res 2048`) recovered **+30 TP (+1.49 pts)** while proving larger 3072 px windows geometrically redundant.
2. **Orthogonal Model Soups Follow an Anchor-Recall Law**: Averaging three complementary trajectories trained from the same initialization — high-recall baseline (`v9A`), online mild photometric augmentation (`v9C2`), and class-weighted IA-BCE (`v9E2`) — into a single inference checkpoint yields zero extra latency and empirically obeys $R_{\text{soup}} \approx \max_i R_i$. Adding a correlated 4th member diluted the high-recall anchor from 1/3 to 1/4 and degraded both Recall and mAP (**−0.34 pts**).
3. **Decoupling Pure Ranking from Native Recall Recovery**: Holding the single checkpoint frozen, source-aware tile-cut fragment suppression, hierarchical empirical-Bayes calibration (production-line / plate / ±50 neighbor fallback / 3-bin lateral position), and 3-way consensus coordinate refinement (mutual IoU ≥ 0.70) lifted mAP@0.5 from **59.78% to 62.23%** at **zero change in FN (fixed at 15)**. Finally, expanding RF-DETR's native query-class selection (`300 → 3000`) within the same forward pass recovered 2 missed defects (**Recall 99.03%**, vs. +0 TP from +840k blind geometric jitter boxes).

> **Honest Framing**: The official semi-final metric $S = 0.2P + 0.6R + 0.2\,\text{mAP}@0.5$ imposes no precision floor; accordingly, the competition operating point appends ultra-low-confidence native candidates to maximize recall (Recall 99.03%, overall Precision 0.0001). For real factory deployment, `src/postprocess/pipeline.py` exposes `--deploy-threshold` so the exact same calibrated ranking model can be switched to any target Precision/Recall SLA without retraining.

---

## System Architecture

<div align="center">
  <img src="assets/architecture.svg" width="98%" alt="End-to-End System Architecture">
</div>

---

## Key Analyses

### 1. Theoretical Window Upper Bound & Scale-Ratio Alignment

<div align="center">
  <img src="assets/geometry_scale_analysis.png" width="96%" alt="Single-Window IoU Upper Bound and Scale-Ratio Alignment">
</div>

### 2. Validation FN Error Attribution & Orthogonal Model Soups

<div align="center">
  <img src="assets/error_and_soup_analysis.png" width="96%" alt="Validation FN Attribution and Orthogonal Model Soups Landscape">
</div>

---

## Results & Ablations

Official semi-final leaderboard progression (920 hidden test plates, 1,345 ground-truth defects):

| Phase | Milestone | Recall | mAP@0.5 | TP / FN | Official Score | Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 8-class RF-DETR Soup baseline transferred to semi-final | 93.83% | 51.75% | 1262 / 83 | **66.65** | — |
| **Phase 1** | Restore rare `qilie` + 3-way Orthogonal Model Soup (`C2+E2+v9A`) | 95.76% | 56.76% | 1288 / 57 | **68.81** | **+2.16** |
| **Phase 2** | 2048 long-context branch + `0.5625× → 1.0×` scale fix | 97.99% | 57.50% | 1318 / 27 | **70.30** | **+1.49** |
| **Phase 3** | Fragment suppression + `bright→0` + Empirical-Bayes priors + 3-view consensus | 98.88% | **62.23%** | 1330 / 15 | **71.78** | **+1.48** |
| **Phase 4** | Native DETR query-pair expansion (`300 → 3000` lossless filter) | **99.03%** | **62.23%** | **1332 / 13** | **71.87** | **+0.09** |
| *Control A* | *4-member Soup `+C2E2` (dilutes high-R anchor 1/3 → 1/4)* | *97.03%* | *57.06%* | *1305 / 40* | *69.63* | *−0.34* |
| *Control B* | *Blind geometric jitter (+840k low-score boxes)* | *98.88%* | *62.23%* | *1330 / 15* | *71.78* | *0.00* |

---

## Quickstart & Self-Test

> **Data Confidentiality**: Per competition NDA, no official plate images, XML annotations, proprietary board statistics, submissions, or competition-trained weights are distributed in this repository. All core algorithmic and mathematical modules can be verified on CPU without private data:

```bash
git clone https://github.com/BenHarden13/aic2026-steel-defect-detection.git
cd aic2026-steel-defect-detection
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Run syntax checks + 13 CPU unit tests (Soft-NMS parity, Model Soups, Priors, Consensus Voting, etc.)
make lint && make test
```

See [README.md](README.md) for the full end-to-end training & inference commands, [docs/technical_deep_dive.md](docs/technical_deep_dive.md) for the complete analysis of 6 falsified hypotheses, and [docs/engineering_reliability.md](docs/engineering_reliability.md) for fail-closed engineering and fault-tolerant GPU scheduling notes.

---

## Citation

```bibtex
@software{aic2026_steel_defect_rfdetr,
  title   = {Scale-Aligned RF-DETR and Orthogonal Model Soups for Ultra-High-Resolution Steel Surface Defect Detection},
  author  = {BenHarden13},
  year    = {2026},
  url     = {https://github.com/BenHarden13/aic2026-steel-defect-detection},
  note    = {8th AIC Algorithm Competition (AI + Steel Track), National 2nd Prize \& Provincial 1st Prize}
}
```
