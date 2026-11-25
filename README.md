<div align="center">

# SteelScale-DETR

**Scale-Aligned RF-DETR & Orthogonal Model Soups for Ultra-High-Resolution (4096 × 3000) Steel Surface Defect Detection**

**第八届全球校园人工智能算法精英大赛（AIC 2026）· 产业命题赛道（AI + 钢铁）**  
**全国二等奖（National 2nd Prize） · 省级一等奖（Provincial 1st Prize）**

[![Tests](https://img.shields.io/badge/Unit_Tests-13%2F13_Passing-059669)](tests/test_core_modules.py)
[![National Award](https://img.shields.io/badge/AIC_2026-National_2nd_Prize-B45309)](https://github.com/BenHarden13/aic2026-steel-defect-detection)
[![Provincial Award](https://img.shields.io/badge/Regional-Provincial_1st_Prize-1D4ED8)](https://github.com/BenHarden13/aic2026-steel-defect-detection)
[![Semi-Final](https://img.shields.io/badge/Semi--Final-71.87_(R_99.03%25)-047857)](#results--ablations)
[![License](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

**简体中文** · [English](README_EN.md) · [Technical Deep Dive](docs/technical_deep_dive.md) · [Engineering Notes](docs/engineering_reliability.md)

<br/>

<img src="assets/hero_evolution.png" width="96%" alt="Single-Variable Leaderboard Trajectory and Recall vs mAP Decoupling">

*同一份固定 RF-DETR Large 推理权重，17 步严格单变量演进：半决赛官方得分 **66.65 → 71.87**（Recall **99.03%**，mAP@0.5 **62.23%**，漏检 **83 → 13**）；红叉标示两项关键受控负对照。*

</div>

---

## TL;DR

在 4096 × 3000 工业线阵灰度钢板表面质检（9 类缺陷，尺度跨度 15 px ↔ 2000+ px，强跨产线域偏移，且赛规禁止跨架构多模型集成）中，常规思路往往把精力耗在换骨干、堆技巧或盲目增广上。通过对每一阶段误差结构的定量拆解，我们发现真正决定上限的并非更重的模型，而是三个容易被忽视的底层机制：

1. **几何上界与尺度一致性决定召回天花板**：对 1024 滑窗下的漏检真值框计算闭式单窗 IoU 理论上界 $\text{IoU}_{\max}(L; S) = \min(L, S) / L$，证明超过 2048 px 的贯穿型纵裂在 1024 窗口下**结构性不可命中（$\text{IoU}_{\max} < 0.50$）**。引入 2048 长窗分支并修复 `slice 2048 → res 1152` 隐蔽的 **0.5625× 分布外尺度错配**为 1.0× 等比输入后，单轴找回 **+30 TP（+1.49 分）**，同时在理论上证明 3072 窗完全冗余。
2. **单权重参数融合遵循「正交性与高召回锚点律」**：从同一预训练初始化出发，构造三条机制正交的训练轨迹——高召回基线（`v9A`）、在线温和光度域适应（`v9C2`）、弱类加权 IA-BCE（`v9E2`）——在参数空间平均为单份权重（Model Soups，零额外推理开销）。实测显示 $R_{\text{soup}} \approx \max_i R_i$；引入同源第四成员反而将高召回锚点权重从 1/3 稀释到 1/4，导致 Recall 与 mAP 双跌（**−0.34 分**）。
3. **纯排序精炼与原生召回扩展的严格解耦**：固定单份权重，依次叠加来源感知内部切缝碎片抑制、经验贝叶斯层级先验校准（产线 / 板号 / 未知板号 ±50 邻板退化 / 横向 3-bin 空间偏移）与三视角强共识坐标修正（两两 IoU ≥ 0.70），在 **FN 严格恒定为 15** 的前提下将线上 mAP@0.5 从 **59.78% 推进至 62.23%**；最后在同一次主视角前向中将 RF-DETR 原生查询对从 300 扩展至 3000 做无损前景去重，精准找回 2 个漏检（对比盲目几何抖动追加 84 万框 +0 TP），将 Recall 推至 **99.03%**。

> **坦诚披露（Honest Framing）**：赛题半决赛客观评分公式为 $S = 0.2P + 0.6R + 0.2\,\text{mAP}@0.5$ 且未设精确率硬门槛，因此排行榜提交工作点通过保留极低分原生尾部来榨干召回（最终 Recall 99.03%，整体 Precision 0.0001）。这一工作点服务于赛题指标，**不适用于直接上线钢厂**。为此，我们在推理主入口中将头部排序与召回尾部完全解耦，并提供 `--deploy-threshold` 参数，实际工业部署可直接复用同一套单权重与校准排序按业务 Precision/Recall SLA 切换工作点。

---

## System Architecture

<div align="center">
  <img src="assets/architecture.svg" width="98%" alt="End-to-End System Architecture">
</div>

整个流水线按职责拆分为三个边界清晰的阶段，每一项核心改进均对应明确的问题机制与可核验的线上实测增量：

| 阶段 | 核心模块 | 解决的底层问题 | 线上实测收益（920 测试图） | 实现入口 |
| :--- | :--- | :--- | :---: | :--- |
| **数据与训练** | 源级防泄露切图 + 对称多尺度恢复 | 消除同板泄露；修复跨架构关闭 RF-DETR 多尺度的陷阱 | 验证部署 mAP **+10.2 pp** | [parse_voc.py](src/data/parse_voc.py) · [build_tiles.py](src/data/build_tiles.py) |
| **参数融合** | 正交三成员 Model Soups（单权重） | 单权重约束下同时融合暗板域适应、弱类排序与高召回锚点 | **67.80 → 68.81** (+1.01) | [photometric.py](src/training/photometric.py) · [model_soup.py](src/training/model_soup.py) |
| **几何对齐** | 2048 长窗 + `0.5625× → 1.0×` 修复 | 消除 >2048 px 超长纵裂单窗 IoU < 0.5 死角与分布外缩框 | **68.81 → 70.30** (+30 TP) | [sliding_window.py](src/inference/sliding_window.py) |
| **碎片与先验** | 来源感知切缝降分 + 经验贝叶斯校准 | 抑制滑窗内部切缝高分碎片；利用产线/板号/横向工艺先验 | **71.29 → 71.75** (mAP +2.30 pp) | [fit_priors.py](src/postprocess/fit_priors.py) · [calibration.py](src/postprocess/calibration.py) |
| **定位与召回** | 三视角强共识改框 + 原生 300→3000 扩展 | 翻过 IoU 0.45–0.499 临门一脚；找回 top-300 截断外真检 | **71.75 → 71.87** (R 99.03%) | [coord_consensus.py](src/postprocess/coord_consensus.py) · [native_query_expand.py](src/inference/native_query_expand.py) |

---

## Key Technical Insights

### 1. 几何上界证明与长窗尺度错配修复

<div align="center">
  <img src="assets/geometry_scale_analysis.png" width="96%" alt="Single-Window IoU Upper Bound and Scale-Ratio Alignment">
</div>

- **用闭式公式定位结构性漏检（图 A）**：在 68.81 停滞后，我们放弃盲目调参，直接对验证集全部漏检框计算单窗覆盖的理论 IoU 上界。当纵裂长度 $L > 2048\text{ px}$ 时，1024 窗口的理论 IoU 严格低于 0.50（验证集 15 个漏检落入红色死区）；切换 2048 窗口后，全板高度 3000 px 范围内理论 IoU 恒大于 0.68（死区漏检数归零），不仅带来单发最大跳涨 **+23 TP（68.81 → 69.97）**，更直接证明 3072 窗口无额外几何收益。
- **审计推理缩放倍率，消除 0.5625× 分布外退化（图 B）**：检查缩放代码发现，初版 `slice 2048 → res 1152` 等效缩放率为 **0.5625×**，远低于 RF-DETR 多尺度训练区间 `[0.97×, 1.28×]`。将其改为 **1.0× 等比 `res 2048`** 后，追加框数量减半（3,047 → 1,563）而纵裂 AP 反升 +4.4 pp，线上同步再增 **+7 TP（69.97 → 70.30）**。

### 2. FN 误差归因与正交 Model Soups 的锚点机制

<div align="center">
  <img src="assets/error_and_soup_analysis.png" width="96%" alt="Validation FN Attribution and Orthogonal Model Soups Landscape">
</div>

- **漏检结构决定后处理设计（图 A）**：长窗修复后剩余 55 个验证漏检中，**50.9%（28/55）仍是 IoU ∈ [0.30, 0.50) 的定位近失**，其中 13 个精准卡在 **0.45–0.499** 的「临门一脚」。我们曾尝试独立的 RefineBox 框精修网络，但它虽然救回 56.2% 近失框，却同时打坏了 11.3% 原本合格的 TP（净亏 −109 TP）。这一教训直接催生了后续的**三视角强共识投票**：仅当主视角与 `res1280`、`vflip` 三方两两同类且 IoU ≥ 0.70 时才按 `0.50/0.25/0.25` 加权微调，并低分备份原几何确保零召回回撤。
- **Model Soups 的「最大召回律」与同源稀释效应（图 B）**：`v9C2`（在线光度）+ `v9E2`（弱类加权）的双成员汤将线上 mAP 推到 56.94%，但 Recall 停在 95.17%；加入高召回单臂 `v9A ep5` 后，三成员汤直接将 Recall 抬升至 **95.76%（+0.59 pp）**，几乎保留了最强成员的召回上界。相反，再叠加一个与 `C2/E2` 同源的合并臂 `C2E2` 组成四成员汤时，高召回锚点权重被从 1/3 稀释到 1/4，线上 Recall 与 mAP 双双下滑（**69.97 → 69.63**）。

### 3. 五级确定性后处理与验证尺子的边界感

- **来源感知切缝碎片治理**：滑窗推理时同步落盘 `sidecar` 元数据记录每个原始框所属窗口坐标，精准区分「真实板边缺陷」与「内部滑窗切缝造成的截断碎片」，仅当相邻窗口存在同类完整大框覆盖（IoS ≥ 0.8）时对其降分；纵裂长窗同样引入置信证据护栏（`score_long >= 0.5 * score_main`），防止弱长窗反杀正确局部框。
- **经验贝叶斯层级先验**：仅使用训练集标注拟合带伪计数平滑的产线先验（$m=100$）、板号残差（$m=20$，比值截断 `[0.5, 2.0]`）与横向 3-bin 空间偏移；对存在产线记忆过拟合风险的辊印、氧化铁皮显式关闭板号校准，对未知板号平滑退化至同产线 ±50 邻近板统计。四级递进提交在 TP/FP 零变化的前提下将 mAP@0.5 从 **60.79% 推至 62.08%**。
- **本地验证尺子的可信域边界**：几十次单变量对照揭示了重要规律——按板号严格隔离的 638 帧全图部署验证集对**模型权重与窗口几何修复**高度可信，但对 **TTA 与跨窗去重**存在反相关（例如跨窗 Soft-NMS 本地 +0.04 pp、线上 +9.27 pp；hflip 本地 −0.7 pp、线上 +1.91 pp），根因是测试集背景伪影与 FP 密度显著高于验证集。

---

## Results & Ablations

### 核心里程碑摘要（半决赛 920 张官方测试图 · 1,345 GT）

| 阶段 | 关键里程碑 | Recall | mAP@0.5 | TP / FN | 线上综合分 | 阶段增量 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 复赛 8 类 RF-DETR 汤直迁半决赛 | 93.83% | 51.75% | 1262 / 83 | **66.65** | — |
| **Phase 1** | 补回 `qilie` + 正交三成员 Model Soups (`C2+E2+v9A`) | 95.76% | 56.76% | 1288 / 57 | **68.81** | **+2.16** |
| **Phase 2** | 2048 长窗分支 + `0.5625× → 1.0×` 尺度对齐 | 97.99% | 57.50% | 1318 / 27 | **70.30** | **+1.49** |
| **Phase 3** | 碎片治理 + `bright→0` + 经验贝叶斯先验 + 三视角强共识 | 98.88% | **62.23%** | 1330 / 15 | **71.78** | **+1.48** |
| **Phase 4** | 原生 DETR 查询对扩展（300 → 3000 几何去重） | **99.03%** | **62.23%** | **1332 / 13** | **71.87** | **+0.09** |

<details>
<summary><b>展开查看全部 17 步单变量线上提交台账（含 2 项受控负对照）</b></summary>

| # | 唯一改动 | Recall | mAP@0.5 | TP / FN | 线上分 | Δ |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: |
| 1 | 复赛 8 类 RF-DETR 汤基线（`bright+0.15` + hflip） | 93.83% | 51.75% | 1262 / 83 | 66.65 | — |
| 2 | 补回稀少类 `qilie`（居中整框 + ×6），单臂 `v9A ep5` | 95.69% | 51.94% | 1287 / 58 | 67.80 | +1.15 |
| 3 | 同轨迹权重平均 `v9A (ep5 + ep12)` | 95.17% | 55.97% | 1280 / 65 | 68.30 | +0.50 |
| 4 | 正交双成员汤 `v9C2 (在线光度) + v9E2 (类加权)` | 95.17% | 56.94% | 1280 / 65 | 68.49 | +0.19 |
| 5 | 正交三成员汤 `C2 + E2 + v9A ep5 (高召回锚点)` | 95.76% | 56.76% | 1288 / 57 | 68.81 | +0.32 |
| 6 | + 2048/512 长窗口分支（`res 1152`，专补超长纵裂） | 97.47% | 57.42% | 1311 / 34 | 69.97 | +1.16 |
| *对照* | *四成员汤 `+C2E2`（同源成员稀释高召回锚点 1/3→1/4）* | *97.03%* | *57.06%* | *1305 / 40* | *69.63* | *−0.34* |
| 7 | 修复长窗尺度错配 `0.5625× → 1.0× (res 2048)` | 97.99% | 57.50% | 1318 / 27 | 70.30 | +0.33 |
| 8 | 补召回尾部 + 纵裂碎片降分 + 产线先验 + 相对分整形（TZP） | 98.74% | 59.50% | 1328 / 17 | 71.15 | +0.85 |
| 9 | 匹配在线光度训练域，推理 `bright 0.15 → 0.0` | 98.88% | 59.78% | 1330 / 15 | 71.29 | +0.14 |
| 10 | + 纵裂长窗置信证据护栏（`score_long >= 0.5 * score_main`） | 98.88% | 60.33% | 1330 / 15 | 71.40 | +0.11 |
| 11 | + 来源感知内部切片边缘降分 + 氧化皮/异物压入 $\sigma=0.35$ | 98.88% | 60.79% | 1330 / 15 | 71.49 | +0.09 |
| 12 | + 产线×板号经验贝叶斯残差校准 | 98.88% | 61.54% | 1330 / 15 | 71.64 | +0.15 |
| 13 | + 横向空间 3-bin 位置先验 | 98.88% | 61.90% | 1330 / 15 | 71.71 | +0.07 |
| 14 | + 记忆风险类（辊印、氧化铁皮）板号先验排除 | 98.88% | 61.99% | 1330 / 15 | 71.73 | +0.02 |
| 15 | + 未知板号退化至同产线邻近板（±50）平滑统计 | 98.88% | 62.08% | 1330 / 15 | 71.75 | +0.02 |
| 16 | + 三视角强共识坐标修正（IoU ≥ 0.70，0.50/0.25/0.25） | 98.88% | 62.23% | 1330 / 15 | 71.78 | +0.03 |
| *对照* | *盲目几何缩放抖动（结疤低分框长轴 ×0.67，追加 84 万框）* | *98.88%* | *62.23%* | *1330 / 15* | *71.78* | *0.00* |
| **17** | **+ 原生 DETR 查询对召回扩展（300 → 3000 无损去重）** | **99.03%** | **62.23%** | **1332 / 13** | **71.87** | **+0.09** |

</details>

### What Didn't Work（被严格证伪的 6 条经典路线）

完整定量分析与归因见 [docs/technical_deep_dive.md](docs/technical_deep_dive.md)：

| 方向 | 定量实测结果 | 根因定位 |
| :--- | :--- | :--- |
| **二次 CNN / GBDT 重排器 + DCR** | 5 折 CV +2.56 pp，**线上 0 收益**（68.49 → 68.48）；DCR 均匀采样 −0.42 pp | 头部 FP 与 TP 视觉几乎同构（标注口径上限）；头部采样破坏全表尾部排序 |
| **独立框精修网络（RefineBox）** | 救回 56.2% 近失框，但**打坏 11.3% 合格 TP**（折算净亏 −109 TP） | TP 基数（1,142）远大于近失 FN（31），门控 AUC 0.78–0.81 不足以保底 |
| **弱类 Copy-Paste 合成** | 30 张视觉质检盲审通过率仅 **9/22** | 钢板轧制方向微纹理难对齐，形成「纹理岛」并在 CLAHE 下被放大 |
| **纵裂碎片启发式拼接** | 验证集 **TP −39**，纵裂 AP 0.332 → 0.300 | 邻近独立局部缺陷易被误连成大框，正确解法是扩大输入感受野（2048 窗） |
| **Background Recalibration Loss** | 验证 Recall 崩至 55.95%，S 跌至 0.399 | 后期高混淆背景伪影被误判为漏标而降权，导致背景 FP 失控 |
| **盲目几何缩放抖动（对照）** | 线上追加 84 万低分框，**TP +0 / mAP +0** | 后验挑选的启发式几何变体无法泛化；候选质量必须源于模型原生前向分布 |

---

## Quickstart & Verification

> **合规声明**：严格遵守赛事数据保密协议，本仓库**不含任何官方赛题原图、XML/COCO 标注、含板号/文件名的统计表、结果包及基于赛题数据训练的权重**。所有核心算法模块均提供纯 CPU 合成单元测试，无需 GPU 或私有数据即可直接验证。

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/BenHarden13/aic2026-steel-defect-detection.git
cd aic2026-steel-defect-detection
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. 纯 CPU 运行 13 项核心模块单元测试与语法校验（无需 GPU / 私有数据）
make lint && make test
```

<details>
<summary><b>展开查看完整端到端命令行（数据切图 → 先验拟合 → 三臂训练 → 权重融合 → 推理）</b></summary>

```bash
# Step 1: 解析 VOC XML 并构建板号分组 5-Fold 防泄露划分
python -m src.data.parse_voc \
  --src-dir /path/to/raw_train --out-json ./work/source.json --out-folds ./work/folds.json

# Step 2: 构建 1024/s768 尺度一致滑窗瓦片数据集
python -m src.data.build_tiles \
  --src-dir /path/to/raw_train --source-json ./work/source.json \
  --folds-json ./work/folds.json --out-dir ./work/tiles_dataset

# Step 3: 离线拟合经验贝叶斯先验表（仅读训练标注）
python -m src.postprocess.fit_priors \
  --source-json ./work/source.json --out-json ./work/priors.json

# Step 4: 训练三条正交分支（不加 --execute 时默认 dry-run 自检配置与分辨率整除性）
python -m src.training.train_rfdetr --config v9A  --data-dir ./work/tiles_dataset --pretrained rf-detr-large-2026.pth --out-dir ./work/out_v9A  --gpu 0 --execute
python -m src.training.train_rfdetr --config v9C2 --data-dir ./work/tiles_dataset --pretrained rf-detr-large-2026.pth --out-dir ./work/out_v9C2 --gpu 0 --execute
python -m src.training.train_rfdetr --config v9E2 --data-dir ./work/tiles_dataset --pretrained rf-detr-large-2026.pth --out-dir ./work/out_v9E2 --gpu 0 --execute

# Step 5: 合成单份推理权重（Model Soups）
python -m src.training.model_soup \
  --ckpts ./work/out_v9C2/checkpoint_8.ckpt,./work/out_v9E2/checkpoint_8.ckpt,./work/out_v9A/checkpoint_5.ckpt \
  --out ./work/model_soup.ckpt

# Step 6: 端到端推理与后处理（工业部署可加 --deploy-threshold 0.35）
bash scripts/run_pipeline.sh /path/to/test_images ./work/model_soup.ckpt ./work/priors.json ./work/out 0
```

</details>

---

## Repository Layout

```text
.
├── assets/                     # 架构矢量图与 300-DPI 实验分析图（均由脚本从真实消融数据生成）
├── configs/                    # 三条正交分支脱敏训练配置（v9A / v9C2 / v9E2）
├── docs/
│   ├── technical_deep_dive.md  # 深度算法复盘：完整思考链与 6 条负结果量化档案
│   └── engineering_reliability.md # 工程笔记：静默失效防御、向量化 Soft-NMS 与容错排程
├── scripts/
│   ├── run_pipeline.sh         # 一键端到端推理与后处理入口
│   └── plot_analysis_figures.py # README 实验分析图复现脚本
├── src/
│   ├── constants.py            # 9 类缺陷唯一真源、四视角配置与固定后处理超参
│   ├── data/                   # VOC 源级解析、板号分组划分、类别感知滑窗切图
│   ├── training/               # 在线温和光度增广、RF-DETR 训练入口、Model Soups 融合
│   ├── inference/              # 滑窗推理、向量化 Soft-NMS、原生查询扩展、自适应显存调度
│   └── postprocess/            # 先验离线拟合、碎片抑制、层级校准、共识改框与流式打包
├── tests/test_core_modules.py  # 13 项纯 CPU 核心算法等价性与不变量单元测试
├── CITATION.cff                # 标准软件引用元数据
├── Makefile                    # 快捷命令（make lint / make test / make figures）
└── pyproject.toml              # 标准 Python 包元数据
```

---

## Limitations & Industrial Deployment Path

在复现与二次开发时，需要清醒认识当前方案的三处边界及对应的工厂落地路径：

1. **工作点切换**：排行榜模式面向极高召回无精确率硬门场景；真实产线在线质检应使用 `--deploy-threshold` 在独立验证集上按业务漏检/过检 SLA 标定全局阈值，将头部高精排序与尾部召回策略解耦。
2. **产线节拍预算**：四视角串行滑窗与原生查询扩展适用于离线高精度评估；在线高速轧制产线可裁剪为「1024 主窗 + 按需 2048 长窗（TensorRT FP16 批推理）」，在毫秒级节拍内保留绝大部分增益。
3. **工艺元数据接入**：先验模块在竞赛中从文件名解析板号，工厂部署可直接对接 MES / PLC 卷号与工艺流，并在新钢种冷启动阶段自动回退至产线默认先验。

---

## Citation

如果本项目的方法分析、负结果复盘或工程组件对你的工业视觉研究与竞赛实践有帮助，欢迎引用：

```bibtex
@software{aic2026_steel_defect_rfdetr,
  title   = {Scale-Aligned RF-DETR and Orthogonal Model Soups for Ultra-High-Resolution Steel Surface Defect Detection},
  author  = {BenHarden13},
  year    = {2026},
  url     = {https://github.com/BenHarden13/aic2026-steel-defect-detection},
  note    = {8th AIC Algorithm Competition (AI + Steel Track), National 2nd Prize \& Provincial 1st Prize}
}
```
