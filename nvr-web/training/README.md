# YOLO26s 俯视人体检测 · 第一轮微调方案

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

## 数据与划分

以 `nvr-web/dataset-labeled/{pos,motion,neg}` 下的 X-AnyLabeling JSON 为准。目录名只表示采样来源，旧 TXT 是预标注。只纳入 `checked=true` 且所有框均无 `review_status=pending` 的图片。保留补标的 `missed` 框。将矩形裁剪到图像边界，再转换为归一化的 YOLO 中心点、宽高。已确认的空标图保留为空标签负样本。

首轮共 1,213 张原图，排除 1 张未复核图和 1 张含待确认框的图。纳入的 1,211 张来自 11 路摄像头，原图均为 416 × 312，包含 582 张有人图、629 张空标图，共 1,066 个人体框。

以图片为单位，按文件名中的通道号分别随机划分，固定种子 `42`。每个通道按总张数的 15% 四舍五入留作测试集，再取同样张数作为验证集，其余用于训练。通道内尽量保持有人图和空标图的比例。小通道受整数取整影响，实际比例略有偏差。

| 子集 | 图片数 | 用途 |
| --- | ---: | --- |
| 训练集 | 845 | 两阶段均用此集更新参数，数据增强仅用于训练 |
| 验证集 | 183 | 监控收敛、早停、选择权重和阈值 |
| 测试集 | 183 | 每轮监测损失，锁定模型和阈值后做最终对照，禁止用于调参、早停或挑选权重 |

保存划分清单并在两阶段复用。采样来自同一天的连续录像，相邻帧可能分入不同子集。这次随机测试主要衡量同机位、相近时段的表现，结果可能偏乐观。由于每轮都会查看测试损失，该测试集已失去严格盲测条件。线上抽查仅验证视频、检测和姿态链路。评估跨日期准确率还需要其他日期、从未参与训练或监测的独立标注录像。

## 两阶段训练

在 Mac 宿主机上用 PyTorch 的 `mps` 后端调用 Apple Silicon GPU。训练输入为 640 × 640，原图等比缩放并填充。放大输入不会恢复采集时丢失的细节。两阶段均使用 AdamW，初始批量为 8。统一内存不足时记录实际批量及调整原因。

| 阶段 | 起始权重 | 参数更新范围 | 训练轮数 | 初始学习率 |
| --- | --- | --- | ---: | ---: |
| 1. 适应单类检测 | `models/yolo26s.pt` | `freeze=10`，冻结模块 0–9 | 15 | 0.001 |
| 2. 适应俯视视角 | 第一阶段的 `weights/best.pt` | `freeze=0`，全量解冻 | 最多 40 | 0.0002 |

第一阶段保留大部分预训练特征，允许骨干末端的 C2PSA、特征融合层和检测头先适应现场数据。第二阶段使用新的优化器和学习率计划，让骨干网络以较小步幅适应俯视角度下的头肩比例和轮廓。若验证指标连续 10 轮未改善，第二阶段可提前结束。`resume=True` 仅用于恢复同一阶段意外中断的训练。

## 断点与损失曲线

两阶段分别保存训练参数、日志和权重。每轮更新 `weights/last.pt`，验证指标改善时保存 `weights/best.pt`。每隔 5 轮另存一份带轮次、优化器状态的完整断点，便于从该阶段恢复训练。训练结束时框架可能精简 `last.pt` 和 `best.pt`，需保留单独的周期断点。

每轮记录训练集、验证集和测试集的检测损失，绘制三组随轮次变化的曲线，并区分两个阶段。验证集与测试集使用相同的评估预处理，关闭随机增强和梯度更新。测试损失仅用于观察变化，只有验证指标参与早停和最佳权重选择。训练时启用数据增强，比较三条曲线时主要观察变化趋势，避免直接用训练损失与测试损失的差值判断过拟合。

## 评估与交付

1. 两阶段共用同一验证集，记录精确率、召回率、mAP50 和 mAP50–95。各自按验证指标选出最佳权重。
2. 训练结束后，在测试集上一次性对照四份权重，分别为线上同型号的 `yolo26n.pt`、原始 `yolo26s.pt` 和两阶段各自的 `best.pt`。统一使用 PyTorch 权重和 640 × 640 输入，结果代表离线单帧表现。线上 CoreML 导出精度和推理速度需另行验证。
3. 固定 IoU ≥ 0.50 做一对一匹配，分通道统计候选阈值 0.10 与[追踪器](../detector.py)默认新建轨迹阈值 0.40 下的精确率、召回率和空景误报率。空景误报率按出现任一人体预测的空标图片数除以空标图片总数计算。没有人体标注的通道不计算召回率。上线前另用连续录像核验轨迹中断和持续误报。

参考 [YOLO26 网络结构](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml) 和 [Ultralytics 微调指南](https://docs.ultralytics.com/guides/finetuning-guide/)。

## 本轮划分明细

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

## 运行与恢复

从项目根目录在 Mac 上执行。首轮使用 Python 3.13.0、PyTorch 2.16.0、torchvision 0.29.2、Ultralytics 8.4.253、Matplotlib 3.11.2。检测服务本身不需要这些训练依赖。确认本地 `nvr-web/models` 已有 `yolo26s.pt` 和 `yolo26n.pt`。本轮首次尝试批量 8 时出现频繁换页，在首个 epoch 完成前停止，随后改为批量 4 从预训练权重重新开始。

```bash
# 已生成数据集时直接复用。转换脚本拒绝覆盖已有目录。
venv/bin/python nvr-web/training/prepare_dataset.py --seed 42

# 只在新运行目录执行。训练、评估均使用 MPS。
RUN="$PWD/nvr-web/training-output/round1"
mkdir -p "$RUN"
caffeinate -i venv/bin/python -u nvr-web/training/train.py --batch 4 --run "$RUN" > "$RUN/train.log" 2>&1
```

训练增强采用 ±10° 旋转、±30% 缩放、水平翻转概率 0.5 和 Mosaic 概率 0.3，每阶段的最后 3 轮关闭 Mosaic。禁用上下翻转及 MixUp。两阶段均使用 FP32，预热 1 轮。独立的训练输出保存在 `nvr-web/training-output`，不会覆盖采集数据或部署权重。

```bash
# 仅在原训练进程已退出、当前阶段尚未完成时恢复。以第一阶段为例。
RUN="$PWD/nvr-web/training-output/round1"
caffeinate -i venv/bin/python -u nvr-web/training/train.py --run "$RUN" --batch 4 \
  --resume "$RUN/stage1/weights/last.pt" >> "$RUN/train.log" 2>&1

# 仅在第一阶段已完成且第二阶段尚未创建时使用。
caffeinate -i venv/bin/python -u nvr-web/training/train.py --run "$RUN" --batch 4 \
  --stage2-only >> "$RUN/train.log" 2>&1
```

第二阶段中断时把路径中的 `stage1` 替换为 `stage2`。若最新文件损坏，改用同阶段最近完整的周期断点，例如 `epoch-005.pt`。以每阶段首轮为第 1 轮，每 5 轮及结束轮由训练回调在精简前复制完整断点。框架自身的周期保存按从 0 开始的编号触发，因此本方案关闭其重复保存，参数文件会显示 `save_period=-1`。恢复原阶段才使用 `--resume`，阶段切换时自动从第一阶段最佳模型开始。

| 运行目录内的文件 | 内容 |
| --- | --- |
| `manifest.csv`、`split.json` | 固定划分、样本摘要及排除原因 |
| `status.json`、`train.log` | 阶段、进度、设备、批量和完整日志 |
| `stage1/`、`stage2/` | 各阶段的 `args.yaml`、`results.csv` 和 `weights/` |
| `loss.csv`、`loss.png` | 每轮更新的三组损失和曲线，跨阶段连续计数 |
| `val_metrics.md`、`test_metrics.md` | 两阶段完成后自动生成的四模型分通道对照，另存同名 JSON |

图中损失为 Ultralytics 的 YOLO26 一对一分支所报告的 `box_loss + cls_loss + l1_loss`，各分量先按批次取均值。训练集采用训练过程记录值，验证集与测试集采用本轮指数移动平均权重。联合优化的目标还包括一对多分支。图中记录原始读数，不平滑，单轮上升也按实显示。

```bash
# 由已保存的 CSV 重绘或对已完成的运行重新评估。
venv/bin/python nvr-web/training/plot_loss.py "$RUN"
venv/bin/python nvr-web/training/evaluate.py --run "$RUN" --split val
venv/bin/python nvr-web/training/evaluate.py --run "$RUN" --split test
```

## 待标图片预打标

从仓库根目录执行。指定新的归档目录，保留上一次备份。脚本复用 [Mac 检测解码](../native_detector.py)，对 `pos`、`motion` 和 `neg` 的每张 JPG 重新推理，输入 640，候选阈值 0.10。省略 `--refresh-coreml` 时使用原有的 TXT 转换和 ONNX 补框流程。

```bash
ARCHIVE="nvr-web/training-output/round1/pending-$(date +%Y%m%d-%H%M%S)"
DETECT_MODEL_COREML="$PWD/nvr-web/models/yolo26s_person_r1_640.mlpackage" \
  venv/bin/python nvr-web/prelabel.py nvr-web/dataset-pending --refresh-coreml "$ARCHIVE"
```

脚本先把现有 JSON 逐份备份到 `original/`，把所有模型输出写入 `predictions/`。仅补齐缺失 JSON，或刷新逐字节符合未复核非空机器模板的 JSON。其余标注保留原样。处理结果记录到 `manifest.csv` 和 `summary.json`。X-AnyLabeling 使用与图片同名的 JSON，模型框含置信度，所有新写入的标注均为 `checked=false`。无框图片也需要复核。原图和采集 TXT 保持不变。

本次共推理 1,205 张，刷新 838 份，新增 345 份，保留 22 份人工标注。写入 2,089 个框，分布在 686 张图中，另有 497 张无框。[复核清单](../training-output/round1/pending-prelabel/review.csv)按优先级从 1 到 4 排列，优先检查 05 通道密集时段、旧框消失的图片和有框的空景采样。第 4 级为 263 张与首轮已确认空标图完全相同的图片，下一轮合并时按内容去重。详见[本次校验结果](../training-output/round1/pending-prelabel/audit.json)。

首轮 05、09 通道均只有空标图。05 通道待标目录中有 19 张已完整复核的运动采样图，含 8 张空图。在其余 11 张密集场景图片上，按 IoU ≥ 0.50、置信度 ≥ 0.10 匹配，114 个人工框命中 42 个，漏检 72 个，另有 21 个预测框未匹配。该小样本集中在同一时段，不能推算其他时段或通道的准确率。
