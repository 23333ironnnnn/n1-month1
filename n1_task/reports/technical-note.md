# 末层注意力更分散，预测会更好吗？

**实验前的预测**　我猜把一部分权重分给其他位置，可能会用上更多相关线索。我的预期是再练 50 步后，B 组的验证损失更低。

**实际修改**　我把 [branch_b.json](../configs/branch_b.json) 中的 last_layer_temperature 从 1 改为 2。在正常缩放后，最后一层的注意力分数再除以 2，排序不变，softmax 分布变平。这里改的是模型内部注意力分配，续写抽样的温度保持不变。

**比较方法**　两组都从去归一化模型第 310 步分出，沿用同一组参数、AdamW 状态、学习率计划和抽取顺序。两组读取相同的 50 步训练窗口，各按自己的温度在固定 128 个验证窗口上评估。[原始代码](../output/month-one/reproduce/original/research/attention/branch_at_310.py) · [与原设置一致的配置副本](../output/month-one/reproduce/original/research/attention/branch_b.json)

| 种子 | A 验证损失 | B 验证损失 | B 减 A | 最后查询位置的平均最高权重 A → B |
|---|---:|---:|---:|---:|
| 2026 | 2.25438 | 2.26272 | +0.00834 | 11.32% → 8.63% |
| 2027 | 2.26085 | 2.25716 | −0.00369 | 12.14% → 9.60% |

权重都变得更分散，但损失变化方向相反。我不能据此认定调高注意力温度会稳定降低损失。下一步可以提前选好一批必须利用较远线索的例子，并增加种子，检查这些例子是否受益。

[共同起点](../output/temperature/2026/shared.json) · [结果表](../output/month-one/results/temperature.csv) · [比较图](../output/month-one/figures/03_temperature.png)
