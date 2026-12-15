# 沈欣雨 · Month 1 ｜ TinyStories GPT

**模型怎样学会续写故事？去掉残差连接、归一化或位置嵌入，结果会怎样？**

[三页实验报告](output/month-one/research-report.pdf)　·　[五项验收索引](output/month-one/gate-guide.md)　·　[复现步骤](output/month-one/reproduce/README.md)

## 从一条故事看训练

[第一篇故事](input/tinystories/训练故事.txt) 以 **One day** 开头。看到 O，猜 n。看到 On，猜 e。看到 One，猜空格。

[编号](tokenizer.py#L6) → [把输入与答案错开一格](data.py#L90) → [六层 GPT](model.py#L115) → [计算损失](train.py#L34) → [反向传播](train.py#L40) → [更新参数](train.py#L50)

## 三个可以现场检查的结果

| 问题 | 观察 | 原始材料 |
|---|---|---|
| 模型在学吗？ | 2,000 步内，验证损失从 5.5954 降到 1.1017。 | [训练曲线](output/month-one/figures/01_baseline.png) · [日志](output/base/metrics.csv) · [续写](output/base/sample.txt) |
| 去掉一个组件会怎样？ | 三次消融中，去掉残差的验证损失上升最多。 | [四组曲线](output/month-one/figures/04_all_runs.png) · [原始比较](output/month-one/results/comparison.csv) |
| 调高末层注意力温度有用吗？ | 最高权重下降，但两次实验的验证损失一升一降。 | [预测与实测](reports/technical-note.md) · [两次结果](output/month-one/figures/03_temperature.png) |

## 如何查看

- **input** 放训练和验证数据。要读英文原文请打开 txt，bin 是程序用的编号。
- **根目录** 放带中文注释的训练与生成代码。配置可在 [configs/baseline.json](configs/baseline.json) 中查看。
- **output** 按实验分组。先打开 [base/log.txt](output/base/log.txt) 看每次验证，再看同一目录中的权重和日志。
- **output/month-one** 集中放报告、图表、结果表和复现脚本。[从这里进入](output/month-one/README.md)

我亲自跑了 [20 步短测](output/smoke-20/metrics.csv)，修订了[架构手绘](docs/architecture.jpg)，提出温度实验预测并改了 [B 组配置](configs/branch_b.json)。AI 助手参与代码实现、长训练和对照实验执行和材料整理。[个人修改与结果](reports/technical-note.md)


[逐格算例](lesson/one-example.md)　·　[口头讲解提纲](reports/day7-oral-exam.md)　·　[按目录浏览图表](output/month-one/README.md)
