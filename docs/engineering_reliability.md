# 工程可靠性与确定性复现实践笔记

竞赛算法跑出高分只是前半程，在共享 GPU 集群与严苛复现验收约束下，**「把实验做得可信、把流水线做得打不死、把最终结果做到逐字节复现」**同样决定了项目的最终成败。本文总结了本项目在工程侧沉淀的四项核心实践。

---

## 一、「静默失效」防御清单（Fail-Closed Engineering）

深度学习实验最可怕的不是程序报错退出，而是**程序正常跑完，但你以为生效的配置其实静默失效了**。项目中我们真实踩过并彻底制度化的典型静默陷阱包括：

1. **增强算子键名拼错或覆盖默认栈**：部分框架对未知增强键名不报错，或传入非空自定义配置后悄悄覆盖默认增强树。
   - **防御**：建立合法算子白名单校验；每次训练启动前（`--dry-run` 模式）显式打印实际生效的分辨率候选表、数据增强栈与 hook 开关。
2. **模型类别表硬编码错位**：早期从 9 类切换到 8 类或调整排序时，推理脚本若沿用旧硬编码列表会导致预测全部贴错标签。
   - **防御**：将 `DEFECT_CLASSES` 固化为单一真源（[src/constants.py](../src/constants.py)），数据集构建、训练与推理显式校验类别名和顺序完全一致，遇到未知类别立即 `raise ValueError`。
3. **过采样导致 COCO `image_id` 折叠**：若复制瓦片时复用了相同的 `image_id`，COCO 索引加载时会把 6 份拷贝折叠成单图叠 6 组框，过采样实际失效。
   - **防御**：在 [build_tiles.py](../src/data/build_tiles.py) 中为每份过采样拷贝分配唯一文件名与递增 `image_id`，并在单元测试中强制断言唯一性。
4. **uint8 像素溢出回绕**：直接在 `uint8` 图像上做亮度平移会导致 `255 + 38 -> 37` 的静默回绕错误。
   - **防御**：统一在 `int16 / float32` 中转计算并 `np.clip(..., 0, 255)` 后再转回 `uint8`。
5. **跨平台 Shell 脚本换行符（CRLF）**：在 Windows 编辑 `.sh` 上传 Linux 执行会触发难以察觉的语法或条件判断失败。
   - **防御**：所有脚本统一 LF 换行符与 `set -euo pipefail`，并对关键产物写完立即回读验证。

---

## 二、向量化 Gaussian Soft-NMS：严格数学等价的 50×+ 加速

在 4 视角滑窗推理（每图数千至上万候选框）场景下，纯 Python 双重循环的 $O(n^2)$ Soft-NMS 成为整个管线的严重瓶颈（实测 GPU 利用率归零、纯 CPU 运行数十分钟无法处理完 25 张图）。

我们在 [sliding_window.py](../src/inference/sliding_window.py) 中将其重构为 NumPy 向量化实现 `vectorized_gaussian_soft_nms`，并设计了严格的等价性单元测试（[test_core_modules.py](../tests/test_core_modules.py)）：
- 保证并列最高分时的 tie-breaking 顺序与标量版完全一致（取首个 `argmax`）；
- 保证 Gaussian 衰减系数 $\exp(-\text{IoU}^2 / \sigma)$ 与 `min_score` 剪枝触发点逐位一致；
- 最终在多组含并列分数、全不重叠、极小框与高密度重叠的随机测试集上验证输出序列逐元素等价。

---

## 三、共享 GPU 集群下的容错调度与断点续跑

真实算力环境往往存在多租户共享 GPU、临时显存波动、甚至外部监控进程定期清理长时间单进程任务的挑战。我们在 [gpu_scheduler.py](../src/inference/gpu_scheduler.py) 中实现了轻量而健壮的调度层：

1. **设备自适应显存准入（`resolve_vram_admission`）**：
   - 不写死「必须空闲 28 GiB」的门槛（那会导致 24 GB / 16 GB 显卡永久挂起）；
   - 自动按主机总显存解析准入门槛：$\min(28, \max(\text{cap} + 2, \text{total} - 4))$（80/48/32 GB 卡保持 28 GiB，24 GB 卡自动降为 20 GiB，16 GB 卡为 14 GiB）；
   - 连续 3 次采样达标才放行，等待期间每 60 秒打印显存水位与可调参数提示，绝不静默假死；
   - 子进程启动时通过 `torch.cuda.set_per_process_memory_fraction` 施加单进程显存硬上限。
2. **8 图分块 + SHA256 契约校验 + 原子落盘**：
   - 将整套推理拆分为每 8 张原图一个独立子进程 chunk，单块运行时间短、显存彻底回收；
   - 每个 chunk 完成后先写入 `.partial.json`，通过完整性校验后再原子 `os.replace` 为正式文件，并写出包含输入图列表、权重 SHA256、脚本 SHA256 与输出 SHA256 的 `.receipt.json`；
   - 发生 OOM 或中断重启时，自动校验契约指纹并无缝复用所有已完成块，仅重跑失败块。

---

## 四、千万级预测记录的流式低内存处理

在竞赛极限召回工作点下，最终 `submission.json` 包含超过 **1,030 万条**记录，解压后体积超过 1.2 GB。若直接 `json.loads()` 读入内存，极易在普通 16–32 GB 内存机器上触发 RAM OOM。

我们在 [coord_consensus.py](../src/postprocess/coord_consensus.py) 和 [pipeline.py](../src/postprocess/pipeline.py) 中实现了两项关键优化：
- **有界内存流式解析器 `stream_json_array`**：按 1 MiB 滑动窗口增量调用 `json.JSONDecoder.raw_decode`，以 $O(1)$ 常量内存逐条遍历顶层 JSON 数组，同时保留原始字节切片支持零开销透传；
- **流式压缩与增量 SHA256 计算**：通过 `zipfile` + `io.BufferedWriter(1 MiB)` 边序列化、边更新 SHA256 摘要、边 Deflate-9 流式写入压缩包，写完后执行 `testzip()` CRC 全量校验再原子替换目标文件。

经实际 A100 验收，全套 920 图端到端流水线从原图到最终压缩包内 JSON 的 SHA256 摘要实现**逐字节 100% 一致复现**。
