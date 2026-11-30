# 数据、实验与复跑范围

## 数据和 teacher

| 资产 | 用法 |
|---|---|
| `data/MNIST/` | 官方 IDX 数据，训练 60,000，测试 10,000。以原始像素除以 255 输入，无数据增强 |
| `reference/mnist_paper/split_manifest.npz` | 将官方训练集划为各 30,000 张的 A 和 B，保存论文对照的可见标签位置 |
| `reference/mnist_paper/teacher_checkpoint.pt` | A 上训练的冻结 CNN，归档测试 accuracy 99.15% |
| `reference/mnist_paper/teacher_logits_B.pt` | 和 B 位置逐一对应的冻结 teacher logits |
| `reference/step_budget_masks.npz` | 早期预算研究的四种机制、每种 5 个开发掩码。主实验在严重 MNAR 开发队列中使用其中对应的 5 个 |

正文在 B 内用固定 seed 9417 分成 24,000 张学生训练池和 6,000 张验证池。标签可见性掩码覆盖 B，MCAR 固定揭示 3,000 个标签，MAR 和 MNAR 的期望揭示量为 3,000。MAR 的抽样概率依赖冻结 teacher 的置信度。轻度和严重 MNAR 中，真实类别 0–4 的标注概率分别为其他类别的 0.2 和 0.05 倍。掩码模拟器用真实类别生成缺失。学生只使用可见的真实标签和可用训练图像上的 teacher 输出。官方测试集在各掩码之间固定。

## 结果的出处与用法

| `archive/` 子目录 | 实验来源 | 复跑及报告用途 |
|---|---|---|
| `snapshot_confirm` | Snapshot confirm 的验证候选和 20 个新评估掩码 100–119 | `run`。正文固定 350 步，预定三组假设 |
| `snapshot_sweep` | Snapshot sweep，复用上述评估掩码 | `run`。正文扫描 100、150、…、500 步，轻量版固定用 160 / 1,050 |
| `step_budget` | 较早的四机制学习曲线，5 个开发掩码，使用固定样本梯度上限 | `run --study appendix`。附录 C，支持跨机制上下文 |
| `fair_ipw` | 上传的公平 IPW 对照，Windows，含逐掩码分割哈希和全网络梯度探针 | 附录 A、B。可复跑，平台差异可能影响置信度 MAR 的排序和数值 |
| `weighted_missingness` | 较早的 Windows IPW-first 对照，30K 学生池 | 附录 A。可复跑该历史协议，保留按类结果和机制交互 |
| `teacher_ablation` | Linux MCAR、原始 30K 学生池和 3 个 student seeds | 附录 A。用同 teacher 和同期计算量比较直接蒸馏与 PPI-only。一次复跑同时输出 v1.2 使用的几种对照 |
| `v12_ablation`、`v12_ablation_linux` | Windows v1.2 原始 550 步实验及 Linux 对照 | 附录 C 使用 Windows 原始运行时间与配对差值。复跑用 `teacher_ablation` 的共享训练代码 |
| `mnar_supervised_single` | 早期轻度 MNAR、一个掩码和一个 student seed | 附录保留原表。可复跑，作描述性比较 |
| `hard_targets` | 上传的 hard-target、统一上限和按预测类可靠性加权结果 | 附录 B。保留历史 CSV、逐掩码诊断和配对区间。当时的训练脚本未找到 |
| `soft_cap` | 上传的 soft-target 上限对照 | 附录 B。已合入原 soft-cap 源码。包内复跑设定为 3.0 nats，历史导出缺原始 cap 配置 |
| `mcar_budget` | 早期 MCAR 宽辅助批次、后期开快照，5 个 seeds | 附录 C。可复跑，用于解释为什么转向轻量快照 |
| `mnar_sensitivity` | 严重 MNAR 的类别比例敏感性 pilot，12 个掩码 200–211 | 附录 D。可复跑并重算固定初始化上的最后一层梯度诊断 |
| `mnar_weights_single` | 早期轻度 MNAR、oracle / 参考比例及收缩权重，单 seed | 附录 D。可复跑，作描述性比较 |
| `paper` | 原项目的论文复现，原归档 1 个 seed、Adam 和 Momentum | `run --study paper` 从冻结 teacher checkpoint 重跑 student；附录 D |
| `earlier_mask_pilots` | 前期 mask stress tests 原始 CSV | 历史记录，供追溯。相关旧实验实现保存在 `ppi_svrg/exploratory/` |

## 指标、预算和推断

- Accuracy 和 0–4 类平均 recall 用百分比。当表列名是 pp 时，差值为百分点。Macro-F1 在原 CSV 中是 0–1，在报告表中乘以 100。Loss 是官方测试集交叉熵。
- 同步数比较固定 Adam 更新次数。同梯度上限比较允许每个基线执行上限内尽量多的整步更新，报告同时给上限和各方法实际花费的样本梯度数。
- 主实验的验证工作与测试评分独立。候选轻量版只在开发掩码上的 IPW 验证交叉熵比较。训练用单位权重。这里的验证 IPW 使用模拟器的已知倾向概率。
- 每个比较按掩码做成对差值，表中 95% t 区间为逐项区间。主准确率检验使用两个基线的单侧 p 值中较大者，再分别对 350 步确认的 3 组假设和扫描的 36 组假设做 Holm 校正。早期四机制步数研究则与三条基线比，并使用自己的 Holm 校正。
- 400 步的发现来自复用同一批评估掩码的探索性扫描。不同掩码仍共用同一个数据划分、冻结 teacher 和测试集，因此区间反映的是这些条件下的掩码波动。
- 时间记录训练更新（含快照）而排除评分。样本梯度数衡量计算预算，实际耗时受到批量大小和硬件影响。
