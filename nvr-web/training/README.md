# YOLO26s 俯视人体检测训练标准

每轮微调分配一个递增版本号。同一版本的各个候选、训练阶段、各轮断点和不同推理格式共用这个版本号。版本登记表为 [versions.json](versions.json)，训练参数与版本校验见 [versioning.py](versioning.py)。

帽子佩戴识别采用独立的图像分类流程。复用人体框时，按[方案 C 的标注与对照实验设计](hat-classification.md)准备数据，保留原有 `person` 标注和人体检测版本谱系。

## 版本谱系

| 版本 | 父版本 | 训练权重 | 状态 |
| --- | --- | --- | --- |
| `base` | 无 | [原始 YOLO26s](../models/yolo26s.pt) | 预训练基座，保留原件 |
| `v1` | `base` | [第一次微调的发布权重](../models/yolo26s_person_r1_640.pt) | 保留回滚，首轮只跑过两阶段 |
| `v2` | `v1` | [v2-C 发布权重](../models/yolo26s_person_v2_640.pt) | 保留回滚，第 47 轮最佳 |
| `v2-E` | `base` | [v2-E 发布权重](../models/yolo26s_person_v2e_640.pt) | 保留回滚，沿用 v2 的完整数据划分，第 50 轮最佳 |
| `v3-A` | `base` | [v3-A 发布权重](../models/yolo26s_person_v3_640.pt) | 当前部署，第 15 轮最佳 |
| `v3-C` | `v2-E` | [v3-C 保留权重](../models/yolo26s_person_v3c_640.pt) | 保留对照，第 17 轮最佳 |

`r1` 是 v1 已有的文件名。现有 CoreML、ONNX 和 PT 文件保持原名。v1 发布 PT 与第一轮第二阶段最佳 PT 的模型参数和缓冲区相同，清理元数据后文件摘要不同。首轮容器导出的 ONNX 与 v1 仓库发布副本计算图一致。登记表分别记录了对应的 SHA-256。旧的 YOLO26n 是历史对照模型，姿态估计有独立的权重。

从 v2 起，`training-output/vN/` 保存这一版的训练记录。开始后即占用该目录，中断恢复沿用原版本。训练完成后人工确认一个候选作为这一代的训练权重，再从它开始下一代。v3 使用 v2-E 作为基线和继续训练的起点，另有两组从原始基座独立起训。版本登记用 `initialized_from` 记录实际起训权重。各候选从起始权重加载模型参数，并建立本次实验的优化器、学习率计划和早停计数。

登记表中的 `deployed` 指向线上版本号。该版本的 `deployment` 记录实际发布的候选、权重、阈值与导出摘要。`selected` 和 `weights` 保留下一轮训练起点。登记新权重不改线上服务。若所有候选都落后于父模型，报告会标明这一点，先保留线上版并复核数据。候选并列时不指定胜者。未经确认不切换训练起点或部署版本。

## 每版独立数据集

每个微调版本对应 `training-output/vN/dataset/` 下的一份独立快照。全量和两阶段共用本版快照。原始基座没有本项目的训练集。首次执行 `start vN` 才生成快照，查看计划不会创建目录。恢复、评估和登记均使用已冻结的版本数据，不重新扫描标注工作区。

| 快照内容 | 用途 |
| --- | --- |
| `images/{train,val,test}/` | 实际模型输入图，v3 高清图的原件另存于 `originals/` |
| `annotations/{train,val,test}/` | 与原图同名的 X-AnyLabeling JSON 原文 |
| `labels/{train,val,test}/` | 从本次复核结果转换的 YOLO TXT，含空标签 |
| `manifest.csv` | 记录来源、通道、划分及图片、JSON、TXT 的 SHA-256 |
| `summary.json`、`dataset.yaml` | 版本、各通道统计、新增及继承数量、排除原因与训练路径 |
| `reviewed-originals/{pos,motion,neg}/`、`reviewed-originals/archive.csv` | 从 v3 开始保存已复核批次的原件及去重对应关系，独立于模型输入和评估划分 |

`dataset-pending/` 只保留待打标、待复核样本，空场也要复核。每批复核完成后移出，尚未入版的放入 `dataset-labeled/`。直接从 pending 冻结导入的批次，在版本快照通过校验后按导入清单归档到对应版本的 `reviewed-originals/`。逐项核对相对路径和图片、JSON 摘要，连同同名采集 TXT 和去重未选用的原件一起移动。保留新批次及内容有变动的文件，归档后重新核验快照及剩余待标样本。

`dataset-labeled` 是累计标注工作区，允许补标和修订。默认只纳入已复核的图片。v3 改用下文的冻结导入目录。所有版本均忽略采集 TXT。快照使用独立文件，修订只会进入以后新建的版本。训练前将新审核样本纳入累计标注集，已从工作区移走的历史图片不会自动补回。

脚本按图片内容摘要沿用历史训练、验证和测试归属，改名、修订 JSON 不改变同一图片的用途。默认对新增图片按通道及正负例分层划分，v3 采用下文固定的跨时段划分。目标比例为 70% / 15% / 15%。生成后拒绝覆盖。在每路训练开始前、最终评估前及登记前核验快照。目录、清单或样本不符时停止。

[v1 数据集](../training-output/v1/dataset/)按[首轮实际划分](../training-output/v1/dataset/manifest.csv)归档，含 845 张训练图、183 张验证图和 183 张测试图。首轮日志、断点与报告仍在 `training-output/round1/`。旧的 `training-output/dataset/` 仅为历史备份，后续流程不再默认读取它。

## v2 四组对照

已选定 `combined_full`（v2-C）。统一复测的验证集 mAP50–95 为 48.70%，测试集为 49.16%。发布 PT 与[第 47 轮权重](../training-output/v2/combined_full/unfrozen/weights/best.pt)的模型参数和缓冲区逐项相同。原件、发布文件及数据清单的摘要已登记。

v2-A、B、D 的权重与断点已清理，无法直接恢复这些分支。保留[四组对比报告](../training-output/v2/comparison.md)、各轮指标、损失曲线和完整数据快照。复测 v2-C 时将[部署回放](../models/README.md)的模型名改为 `yolo26s_person_v2_640`，无需重新运行四组评估。

本版 [训练计划](../training-output/v2/plan.json) 使用两份训练清单。每份清单分别跑全量和两阶段。登记表的 `compare_training_sets` 仅对 v2 启用此对照。各候选从同一份 v1 权重独立开始，顺序如下。

| 候选 | 训练数据 | 训练图 | 其中空景 | 训练方式 |
| --- | --- | ---: | ---: | --- |
| `new_full` | 本次新增 | 484 | 83 | 全量 |
| `new_two_stage` | 本次新增 | 484 | 83 | 两阶段 |
| `combined_full` | 新增及 v1 训练集 | 1,329 | 521 | 全量 |
| `combined_two_stage` | 新增及 v1 训练集 | 1,329 | 521 | 两阶段 |

- [导入清单](../training-output/v2-import/import.csv) 共 954 张。256 张与 v1 重复，沿用历史划分。[6 张仍有待确认框](../training-output/v2-import/needs_review.csv)保留在累计标注区，本版不参与训练和评估。其余 692 张来自 CH05 和 CH09，按通道及正负例划为 484 / 104 / 104 张。
- 以 X-AnyLabeling JSON 的人体框确定正负例。pending 的 79 张 neg 全部保留。42 张空景中有 7 张已收录，新增 35 张空景分配 26 / 4 / 5 张。其余 37 张含人，按正例使用。其他来源的空景也全部保留。
- [版本清单](../training-output/v2/dataset/manifest.csv) 的 cohort 标注新增和历史归属。`new.yaml` 通过 `train-new.txt` 限制训练图，`dataset.yaml` 使用全部训练图。四组和 v1 基线共用 287 张验证图、287 张测试图，每份均含 183 张历史图和 104 张新增图。v1 的验证图和测试图不回流训练。
- 对照报告分别列出训练数据变化、微调方式变化带来的指标差值，并单列历史样本、新增样本、各通道和 neg 确认空景。合并组每轮更新步数更多，结论适用于当前轮数预算。图像按帧划分，同一视频相邻帧的场景可能相似。
- [输出目录](../training-output/v2/) 下各候选的 `status.json` 和 `loss.png` 随训练更新。每个阶段独立保存断点。四组完成后自动写入 `val_metrics.md`、`comparison.json` 和 `test_metrics.md`。仅比较检测结果，追踪抖动和延迟需另做视频验证。

## v2 基座对照与上线

[基座对照](../training-output/v2-base/report.md)沿用冻结的 v2 快照。V2-E 全量微调 55 轮，测试 mAP50–95 为 50.19%。V2-F 先冻结 15 轮再解冻 40 轮，测试 mAP50–95 为 48.66%。已发布 V2-E，详见[线上回放与回滚](../models/README.md)。

[V2-C 高清泛化测试](reports/v2-hd-20261225/README.md)记录了不同推理尺寸的精确率、召回率、mAP 和预标注对结果的影响。

## v3 推理降采样与三组微调

[实际计划](../training-output/v3/plan.json)按下表顺序执行。三组共用 640×640 输入、MPS、FP32、batch 4、seed 42 和同一份快照。[统一复测](../training-output/v3/comparison.md)中 C 的验证集 mAP50–95 最高（65.16%）。2026 年 12 月 30 日按人工选择部署 A（验证 64.71%，测试 59.65%），保留 C 及原始断点。A 训练 25 轮，B 训练 15 + 22 轮，C 训练 27 轮。[上线回放和回滚](../models/README.md)记录了实际部署结果。

| 候选 | 初始权重 | 训练方式 |
| --- | --- | --- |
| `base_full` | 原始 YOLO26s | 全量，最多 55 轮 |
| `base_two_stage` | 原始 YOLO26s | 冻结模块 0–9 训练 15 轮，从本组第一阶段最佳权重解冻，最多再训练 40 轮 |
| `deployed_full` | v2-E 发布 PT | 全量，最多 55 轮，重建优化器和学习率计划 |

### 数据来源与划分

[导入脚本](import_v3.py)读取已冻结的 v2 快照，并核对 v1 的继承关系。直接使用 845 张 v1 训练图及 484 张 v2 新增训练图。历史验证、测试各 287 张留在原版本供回归检查，均不进入 v3 训练和选版。

本批已确认完成标注的 pending 共 1,692 份，按图片 SHA-256 保留 1,626 张。65 组重复图中有 62 组的标注不同，取最后保存的整份 JSON。另有 3 份 checked=false 和 2 份带待确认框的 JSON，按本批确认保留现有标注，例外限定到文件名和 JSON 摘要。全部 1,692 对原图和 JSON、617 份采集 TXT 已从 pending 移至 [v3 原件归档](../training-output/v3/dataset/reviewed-originals/)，内容未改动。[归档清单](../training-output/v3/dataset/reviewed-originals/archive.csv)的 `selected` 列指向实际入选的原图。另见[导入记录](../training-output/v3-import/pending.csv)和[审核标记明细](../training-output/v3-import/audit.json)。

[实际划分](../training-output/v3-import/split.csv)沿用原计划中的 12 月 23 日验证图和 24 日 16 时前测试图，均为真实 640×480 子码流。原计划的 17 张训练图已移出 pending，本次新增 260 张训练图均在留出时段外。三个候选的训练、验证、测试划分完全相同。

| 集合 | 历史图 | 新图 | 图片合计 | 人体框 | 空景 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 1,329 | 1,210 | 2,539 | 12,193 | 553 |
| 验证 | 0 | 208 | 208 | 1,262 | 3 |
| 测试 | 0 | 208 | 208 | 1,376 | 8 |

验证和测试空景数量少，解读误报率时应同时看误报张数。

### 高清降采样

[数据准备](prepare_dataset.py)按 [NativeLink.send](../detector.py) 的长边限制和 OpenCV `INTER_AREA`，将全部 765 张 1920×1080 原图直接等比缩至 640×360，用无损 PNG 保存。另有 100 张已缩至 640×360 的图、345 张 640×480 的训练图及历史 416×312 图，均沿用输入文件。保留原始归一化框。标准补边与 [原生检测](../native_detector.py) 一致，640×360 的上下各填充 140 行灰色 114。训练仍有常规增强，关闭旧计划的 4∶3 拉伸、模拟模糊及 JPEG 重压缩。

[清单](../training-output/v3/dataset/manifest.csv)中 `source` 与 `image_sha256` 对应原图，`input_name` 与 `input_sha256` 对应实际加载的文件。原始 JSON 保留原图坐标。已[逐张核验](../training-output/v3/input_check.json)全部高清图的降采样像素、无增强补边及 5,845 个框的坐标。训练快照 SHA-256 为 `5808e83c3b822b789aa35e4ba9ab466fe818c436e595cff3f4ca13811b0125dd`。

## v4 六组微调

[训练计划](../training-output/v4/plan.json)采用三个独立起点，每个起点跑全量和两阶段微调。按表格顺序逐行运行，左侧全量先于右侧两阶段。v3-A 同时作为未微调的对照，六组训练结束后统一评估，不自动切换线上服务。

| 起点 | 全量 | 两阶段 |
| --- | --- | --- |
| v3-A | v4-A · `v3a_full` | v4-B · `v3a_two_stage` |
| v3-C | v4-C · `v3c_full` | v4-D · `v3c_two_stage` |
| YOLO26s 基座 | v4-E · `base_full` | v4-F · `base_two_stage` |

[导入脚本](import_v4.py)使用 v3 快照中的原图和原标注，继承 2,539 张历史训练图。新批次经复核共 144 张，含 119 张有人图、25 张空场图、418 个人体框，全部加入训练。原件已按[归档清单](../training-output/v4/dataset/reviewed-originals/archive.csv)移出 pending。CH01 的一个框下缘超出画面约 0.33 像素，转换时已裁剪，原始 JSON 未改动。

[数据集](../training-output/v4/dataset/summary.json)共 3,099 张，训练 2,683 张，验证和测试各 208 张。[像素核验](../training-output/v4/input_check.json)覆盖 841 张高清图及 6,064 个框。沿用 v3 的 CH02、CH05、CH06、CH09 真实子码流留出集，v1、v2 的历史留出图不参与训练。本批 CH01、CH03、CH04、CH07、CH14 只出现在训练集，不能从这次对照推断这些通道的误报率变化。

查看[当前阶段](../training-output/v4/status.json)和[训练日志](../training-output/v4-job/train.log)。各候选目录内的 `status.json` 记录轮次。若训练中断，确认原进程已退出后，可在项目根目录执行 `caffeinate -i venv/bin/python -B -u nvr-web/training/train.py resume v4`，继续使用已核验的快照和断点。

## 每版双路线对照

| 路线 | 起点 | 可训练范围 | 轮数上限 | 初始学习率 | 早停耐心 |
| --- | --- | --- | ---: | ---: | ---: |
| A · `full/unfrozen` | 上一代选定的 PT | 从首轮起全量更新，`freeze=0` | 55 | 0.0002 | 10 |
| B · `two_stage/stage1` | 与 A 相同的 PT | 冻结模块 0–9，`freeze=10` | 15 | 0.001 | 关闭 |
| B · `two_stage/stage2` | B 第一阶段的 `best.pt` | 全量解冻，`freeze=0`，新优化器 | 40 | 0.0002 | 10 |

候选在 Mac 上顺序执行，各最多 55 轮，早停可能导致实际轮数不同。统一使用 MPS、640 × 640、batch 4、AdamW、FP32、种子 42 和相同的增强参数。旋转 ±10°、缩放 ±30%、水平翻转概率 0.5、Mosaic 概率 0.3，各阶段最后 3 轮关闭 Mosaic。预热 1 轮，关闭 MixUp 和上下翻转。两路比较的是完整训练方案，学习率计划与优化器重启也会影响结果。

## 比较与选版

1. 各候选独立保存每轮的 `last.pt`、验证最佳 `best.pt`、每 5 轮及结束轮的完整断点。分别记录训练、验证、测试损失和曲线。测试损失只作观察。
2. 同一验证集上重新评估父模型和每个候选的最终阶段最佳权重。以验证集 mAP50–95 较高者为优，相同时依次比较 0.40 阈值下的召回率、空景误报图数（少者优先）和精确率。父模型作基线，另报最优候选是否超过父模型。
3. 锁定验证集推荐结果和全部权重摘要后，再统一对照测试集。报告 mAP50、mAP50–95 及分通道的精确率、召回率、漏检、误检与空景误报。固定阈值 0.10 和 0.40，TP 匹配 IoU ≥ 0.50。测试集不参与选版。关注 CH02、CH06 人体移动和遮挡，以及 CH05、CH09 新增有人场景。
4. 选定权重后，发布文件使用 `yolo26s_person_vN_640` 加相应扩展名。按[部署说明](../models/README.md)检查导出一致性、实时追踪及回滚。上线验证通过后再更新登记表的 `deployed` 和该版的发布文件摘要。保留各版独立文件。

## 操作入口

在仓库根目录执行。默认命令只校验计划使用的起始权重并显示下一版计划，不创建训练目录或加载训练框架。

```bash
venv/bin/python nvr-web/training/train.py plan

# 只读核对已登记版本或训练中版本的数据集及其与训练清单的对应关系
venv/bin/python nvr-web/training/train.py verify v2
```

v3 已完成，见[训练日志](../training-output/v3-job/train.log)和[最终状态](../training-output/v3/status.json)。下方记录首次启动方式，已有目录无需重新导入或启动。

```bash
# 仅在原始数据与本批一致且没有导入目录时执行
venv/bin/python -B nvr-web/training/import_v3.py
caffeinate -i venv/bin/python -u nvr-web/training/train.py start v3
```

```bash
# 仅在进程已停止且训练未完成时执行，默认读取首个未完成阶段的 last.pt
caffeinate -i venv/bin/python -u nvr-web/training/train.py resume v3

# 如需退回同阶段完整断点，可改用以下命令
caffeinate -i venv/bin/python -u nvr-web/training/train.py resume v3 \
  --checkpoint nvr-web/training-output/v3/base_two_stage/stage2/weights/epoch-005.pt
```

选版示例仅表示用法。实际根据验证结果从本版 plan.json 的 routes 中选定一个候选。登记前核验训练状态、划分清单、评估报告与全部权重摘要，禁止覆盖已登记版本。

```bash
venv/bin/python nvr-web/training/train.py accept v3 --candidate base_full
```

| 每版目录内的路径 | 内容 |
| --- | --- |
| `plan.json`、`manifest.csv`、`dataset/` | 父权重与摘要、固定训练配置、样本清单及唯一数据快照 |
| `status.json` | 当前路线、阶段、评估状态或错误 |
| 各候选的同名目录 | 每路的 `loss.csv`、`loss.png`、阶段参数、训练结果与断点 |
| `comparison.md`、`comparison.json` | 对照汇总及验证集选版记录，含各权重摘要 |
| `val_metrics.md`、`test_metrics.md` | 父模型与各候选对照，另有同名 JSON |

训练产物与原始数据不入 Git。迁移机器时另行备份每版完整的 `dataset/`、运行目录、选定的 PT 和发布文件。迁移后若项目路径变动，需同步修改各版 `dataset.yaml` 的绝对路径。检查流程可在根目录运行 `venv/bin/python -B -m unittest discover -s nvr-web/training`，测试使用临时文件和模拟结果。

---

# v1 历史记录

目标是在控制空景误报的前提下，提高弯腰、坐姿、局部遮挡和远距离人体的召回率。训练对象为 [YOLO26s 检测模型](../models/yolo26s.pt)，只保留 `0 = person`。首轮以 YOLO26n 640 为基线。训练完成后，Mac CoreML 和容器 ONNX 已切到微调后的 YOLO26s 640，姿态模型和追踪器保持不变。详见[部署与回滚说明](../models/README.md)。

## 第一轮实测结果

2026 年 12 月 22 日在 16 GB Apple M4 上使用 MPS，批量为 4。第一阶段完成 15 轮，验证集 mAP50–95 最佳值为 0.516，出现在第 10 轮。第二阶段完成 34 轮后早停，第 24 轮（全局第 39 轮）验证集 mAP50–95 为 0.527。按验证集表现选用[第二阶段最佳权重](../training-output/round1/stage2/weights/best.pt)。

固定输入 640、置信度 0.40、IoU 0.50，在 183 张测试图的 158 个人体框上测得以下结果。

| 检测权重 | 精确率 | 召回率 | 漏检框 | 误检框 | 有误报的空标图 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 YOLO26n | 92.6% | 47.5% | 83 | 6 | 2/96 |
| 原始 YOLO26s | 91.6% | 75.9% | 38 | 11 | 3/96 |
| 第一阶段最佳 | 97.9% | 87.3% | 20 | 3 | 0/96 |
| 第二阶段最佳 | 95.4% | 92.4% | 12 | 7 | 1/96 |

与第一阶段相比，第二阶段在 0.40 下少漏 8 个框，多出 4 个误检框。降至候选阈值 0.10 时，第一阶段精确率和召回率分别为 92.0% 和 94.9%，第二阶段为 90.9% 和 94.3%。实际追踪分两档使用置信度，需用连续视频确认新建和维持轨迹的综合效果。

49 轮中，训练、验证、测试损失从 3.274、2.372、2.202 变为 1.731、1.686、1.789。末轮损失与最佳模型的评估对应不同轮次。共保留 10 份含优化器状态的独立断点。以下链接指向本地输出，复制代码仓库时需另行保留该目录。

[损失曲线](../training-output/round1/loss.png) · [逐轮损失](../training-output/round1/loss.csv) · [验证集对照](../training-output/round1/val_metrics.md) · [测试集对照](../training-output/round1/test_metrics.md) · [划分清单](../training-output/round1/manifest.csv)

## 首轮数据与划分

以 `nvr-web/dataset-labeled/{pos,motion,neg}` 下的 X-AnyLabeling JSON 为准。目录名只表示采样来源，旧 TXT 是预标注。只纳入 `checked=true` 且所有框均无 `review_status=pending` 的图片。保留补标的 `missed` 框。将矩形裁剪到图像边界，再转换为归一化的 YOLO 中心点、宽高。已确认的空标图保留为空标签负样本。

首轮共 1,213 张原图，排除 1 张未复核图和 1 张含待确认框的图。纳入的 1,211 张来自 11 路摄像头，原图均为 416 × 312，包含 582 张有人图、629 张空标图，共 1,066 个人体框。

以图片为单位，按文件名中的通道号分别随机划分，固定种子 `42`。每个通道按总张数的 15% 四舍五入留作测试集，再取同样张数作为验证集，其余用于训练。通道内尽量保持有人图和空标图的比例。小通道受整数取整影响，实际比例略有偏差。

| 子集 | 图片数 | 用途 |
| --- | ---: | --- |
| 训练集 | 845 | 两阶段均用此集更新参数，数据增强仅用于训练 |
| 验证集 | 183 | 监控收敛、早停、选择权重和阈值 |
| 测试集 | 183 | 每轮监测损失，锁定模型和阈值后做最终对照，禁止用于调参、早停或挑选权重 |

保存划分清单并在两阶段复用。采样来自同一天的连续录像，相邻帧可能分入不同子集。这次随机测试主要衡量同机位、相近时段的表现，结果可能偏乐观。由于每轮都会查看测试损失，该测试集已失去严格盲测条件。线上抽查仅验证视频、检测和姿态链路。评估跨日期准确率还需要其他日期、从未参与训练或监测的独立标注录像。

## 首轮两阶段训练

在 Mac 宿主机上用 PyTorch 的 `mps` 后端调用 Apple Silicon GPU。训练输入为 640 × 640，原图等比缩放并填充。放大输入不会恢复采集时丢失的细节。两阶段均使用 AdamW，初始批量为 8。统一内存不足时记录实际批量及调整原因。

| 阶段 | 起始权重 | 参数更新范围 | 训练轮数 | 初始学习率 |
| --- | --- | --- | ---: | ---: |
| 1. 适应单类检测 | `models/yolo26s.pt` | `freeze=10`，冻结模块 0–9 | 15 | 0.001 |
| 2. 适应俯视视角 | 第一阶段的 `weights/best.pt` | `freeze=0`，全量解冻 | 最多 40 | 0.0002 |

第一阶段保留大部分预训练特征，允许骨干末端的 C2PSA、特征融合层和检测头先适应现场数据。第二阶段使用新的优化器和学习率计划，让骨干网络以较小步幅适应俯视角度下的头肩比例和轮廓。若验证指标连续 10 轮未改善，第二阶段可提前结束。`resume=True` 仅用于恢复同一阶段意外中断的训练。

## 断点与损失曲线

两阶段分别保存训练参数、日志和权重。每轮更新 `weights/last.pt`，验证指标改善时保存 `weights/best.pt`。每隔 5 轮另存一份带轮次、优化器状态的完整断点，便于从该阶段恢复训练。训练结束时框架可能精简 `last.pt` 和 `best.pt`，需保留单独的周期断点。

每轮记录训练集、验证集和测试集的检测损失，绘制三组随轮次变化的曲线，并区分两个阶段。验证集与测试集使用相同的评估预处理，关闭随机增强和梯度更新。测试损失仅用于观察变化，只有验证指标参与早停和最佳权重选择。训练时启用数据增强，比较三条曲线时主要观察变化趋势，避免直接用训练损失与测试损失的差值判断过拟合。

## 首轮评估与交付

1. 两阶段共用同一验证集，记录精确率、召回率、mAP50 和 mAP50–95。各自按验证指标选出最佳权重。
2. 训练结束后，在测试集上一次性对照四份权重，分别为线上同型号的 `yolo26n.pt`、原始 `yolo26s.pt` 和两阶段各自的 `best.pt`。统一使用 PyTorch 权重和 640 × 640 输入，结果代表离线单帧表现。线上 CoreML 导出精度和推理速度需另行验证。
3. 固定 IoU ≥ 0.50 做一对一匹配，分通道统计候选阈值 0.10 与[追踪器](../detector.py)默认新建轨迹阈值 0.40 下的精确率、召回率和空景误报率。空景误报率按出现任一人体预测的空标图片数除以空标图片总数计算。没有人体标注的通道不计算召回率。上线前另用连续录像核验轨迹中断和持续误报。

参考 [YOLO26 网络结构](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml) 和 [Ultralytics 微调指南](https://docs.ultralytics.com/guides/finetuning-guide/)。

## 首轮划分明细

| 通道 | 总图数 | 训练 | 验证 | 测试 | 测试有人图 | 测试人体框 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ch02 | 160 | 112 | 24 | 24 | 24 | 50 |
| ch04 | 137 | 95 | 21 | 21 | 0 | 0 |
| ch05 | 118 | 82 | 18 | 18 | 0 | 0 |
| ch06 | 156 | 110 | 23 | 23 | 23 | 64 |
| ch07 | 158 | 110 | 24 | 24 | 22 | 24 |
| ch09 | 153 | 107 | 23 | 23 | 0 | 0 |
| ch10 | 19 | 13 | 3 | 3 | 0 | 0 |
| ch12 | 18 | 12 | 3 | 3 | 0 | 0 |
| ch13 | 11 | 7 | 2 | 2 | 0 | 0 |
| ch14 | 160 | 112 | 24 | 24 | 7 | 9 |
| ch15 | 121 | 85 | 18 | 18 | 11 | 11 |
| 合计 | 1,211 | 845 | 183 | 183 | 87 | 158 |

测试集有 96 张空标图。ch04、05、09、10、12、13 的测试样本只能评估误报。ch02 和 ch06 的测试样本都有人，不能单独估计其空图误报率。本地划分清单记录原图、JSON 和转换后标签的 SHA-256。

## 首轮环境与历史结果复查

从项目根目录在 Mac 上执行。首轮使用 Python 3.13.0、PyTorch 2.16.0、torchvision 0.29.2、Ultralytics 8.4.253、Matplotlib 3.11.2。检测服务本身不需要这些训练依赖。确认本地 `nvr-web/models` 已有 `yolo26s.pt` 和 `yolo26n.pt`。本轮首次尝试批量 8 时出现频繁换页，在首个 epoch 完成前停止，随后改为批量 4 从预训练权重重新开始。

图中损失为 Ultralytics 的 YOLO26 一对一分支所报告的 `box_loss + cls_loss + l1_loss`，各分量先按批次取均值。训练集采用训练过程记录值，验证集与测试集采用本轮指数移动平均权重。联合优化的目标还包括一对多分支。图中记录原始读数，不平滑，单轮上升也按实显示。

```bash
# 由已保存的 CSV 重绘或对已完成的运行重新评估。
RUN="$PWD/nvr-web/training-output/round1"
venv/bin/python nvr-web/training/plot_loss.py "$RUN"
venv/bin/python nvr-web/training/evaluate.py --run "$RUN" --split val
venv/bin/python nvr-web/training/evaluate.py --run "$RUN" --split test
```

## 待标图片预打标

从仓库根目录执行。指定新的归档目录，保留上一次备份。脚本复用 [Mac 检测解码](../native_detector.py)，对 `pos`、`motion` 和 `neg` 的每张 JPG 重新推理，输入 640，候选阈值 0.10。省略 `--refresh-coreml` 时使用原有的 TXT 转换和 ONNX 补框流程。

```bash
ARCHIVE="nvr-web/training-output/v2/pending-$(date +%Y%m%d-%H%M%S)"
DETECT_MODEL_COREML="$PWD/nvr-web/models/yolo26s_person_v2_640.mlpackage" \
  venv/bin/python nvr-web/prelabel.py nvr-web/dataset-pending --refresh-coreml "$ARCHIVE"
```

脚本先把现有 JSON 逐份备份到 `original/`，把所有模型输出写入 `predictions/`。仅补齐缺失 JSON，或刷新逐字节符合未复核非空机器模板的 JSON。其余标注保留原样。处理结果记录到 `manifest.csv` 和 `summary.json`。X-AnyLabeling 使用与图片同名的 JSON，模型框含置信度，所有新写入的标注均为 `checked=false`。无框图片也需要复核。原图和采集 TXT 保持不变。

首轮使用 v1 共推理 1,205 张，刷新 838 份，新增 345 份，保留 22 份人工标注。写入 2,089 个框，分布在 686 张图中，另有 497 张无框。[复核清单](../training-output/round1/pending-prelabel/review.csv)按优先级从 1 到 4 排列，优先检查 05 通道密集时段、旧框消失的图片和有框的空景采样。第 4 级为 263 张与首轮已确认空标图完全相同的图片，下一轮合并时按内容去重。详见[本次校验结果](../training-output/round1/pending-prelabel/audit.json)。

首轮 05、09 通道均只有空标图。05 通道待标目录中有 19 张已完整复核的运动采样图，含 8 张空图。在其余 11 张密集场景图片上，按 IoU ≥ 0.50、置信度 ≥ 0.10 匹配，114 个人工框命中 42 个，漏检 72 个，另有 21 个预测框未匹配。该小样本集中在同一时段，不能推算其他时段或通道的准确率。
