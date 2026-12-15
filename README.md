# TinyStories GPT 训练与消融实验

**沈欣雨　N1 AI School　Month 1**　　2026 年 12 月 15 日

[实验与 AI 使用报告（PDF，2 页）](Month1-Report.pdf)　　[模型结构](n1_task/model.py#L96)　　[训练流程](n1_task/train.py#L22)　　[验证损失原始数据](n1_task/output/month-one/results/comparison.csv)

[下载完整项目包（含权重，578 MiB）](https://github.com/23333ironnnnn/n1-month1/releases/download/month1-final/Month-One-Submission.zip)　　[五项复核索引](n1_task/output/month-one/gate-guide.md)　　[复现说明](n1_task/output/month-one/reproduce/README.md)

同样训练 2,000 步，去掉哪个组件对预测影响最大？我在 TinyStories 故事子集上比较了四组模型。**去掉残差连接后，验证损失从完整模型的 1.1017 升到 3.0498，变化最大。**

![四组模型每隔 100 步记录的验证损失](n1_task/output/month-one/figures/04_all_runs.png)

## 从一句故事看训练

训练集的第一篇故事以 `One day` 开头。把答案相对输入向后错开一格，原文就给出了每一步的监督目标。

| 看得到的文字 | 下一个字节 | 正确编号 |
| --- | --- | ---: |
| O | n | 110 |
| On | e | 101 |
| One | 空格 | 32 |

训练和验证分别从 2,316 篇、640 篇故事中抽样。两集按整篇文本去重，相似改写仍可能存在。模型使用 256 个字节编号和一个故事结束标记。因果遮罩让预测时看不到后文。

| 训练环节 | 计算过程 | 实现位置 |
| --- | --- | --- |
| 数据 | 每批随机抽 4 段，每段连续取 129 个编号，拆成两张 4 × 128 的输入和答案表 | [字节编号](n1_task/tokenizer.py#L6) 和 [窗口取样](n1_task/data.py#L90) |
| 模型 | 每个位置用 384 个数表示。经过 6 层 Transformer，每层 6 个头，最后得到 257 个候选分数 | [因果注意力](n1_task/model.py#L55) 和 [模型前向计算](n1_task/model.py#L115) |
| 更新 | 每批损失除以 4 后反向传播。累积 4 批，AdamW 更新一次，共 2,048 个预测目标 | [交叉熵](n1_task/model.py#L127)、[反向传播](n1_task/train.py#L40) 和 [参数更新](n1_task/train.py#L50) |
| 检查 | 每 100 步在固定的 8 批验证样本上计算平均损失，验证和续写都不更新权重 | [验证](n1_task/train.py#L55) 和 [续写](n1_task/model.py#L134) |

## 对照结果与局限

四组模型使用相同的初始参数、样本顺序和学习率计划。随机种子为 2026，每组共处理 4,096,000 个预测目标，以下按第 2,000 步比较。损失越低越好。

| 设置 | 训练损失 | 验证损失 | 相对完整模型的验证损失增量 |
| --- | ---: | ---: | ---: |
| 完整模型 | 1.0427 | 1.1017 | — |
| 去残差 | 3.0838 | 3.0498 | +1.9481 |
| 去层归一化 | 1.3910 | 1.4354 | +0.3337 |
| 去位置嵌入 | 1.1763 | 1.2166 | +0.1149 |

从[完整模型的训练与验证曲线](n1_task/output/month-one/figures/01_baseline.png)可以看到，验证损失从 5.5954 降至 1.1017。单个种子的结果支持残差连接对这次训练有帮助。仅凭终点损失，还不能判断是否发生了梯度消失。

给定加粗的开头，以下是[模型的实际续写](n1_task/output/base/sample.txt)。

> **Once upon a time**, there was a big small in the sun. He was a shining and sprished. He had a cut

模型能接出常见句式，但仍会写出 “a big small” 和 “sprished”。这也是我保留生成原文的原因，损失下降和句子通顺是两项不同的观察。

## 我改动的一处配置

我猜，注意力分散一些，模型可能用到更多上下文，从而降低验证损失。我把 [B 组的末层注意力温度](n1_task/configs/branch_b.json) 从 1 改为 2。最后一层的注意力分数在 softmax 前再除以 2，生成时的采样温度保持不变。

每个种子下，两组从去掉层归一化模型的第 310 步出发，共用同一份权重和优化器状态，再训练相同的 50 步数据。第 360 步用固定的 128 个验证窗口比较。

![两个随机种子下的注意力温度对照](n1_task/output/month-one/figures/03_temperature.png)

两个种子下，最后一个查询位置的平均最高注意力权重分别从 11.32% 降到 8.63%、从 12.14% 降到 9.60%。但验证损失一次升高、一次降低。[这两次记录](n1_task/output/month-one/results/temperature.csv)没有稳定支持我的预测。下一步我想预先选出必须用到较远线索的题，增加种子再比较。

## 个人贡献和 AI 使用说明

我亲自运行了 20 步短测，修订了模型架构手绘图，提出温度对照的预测并修改 B 组配置。短测每步只用一小批，共 10,240 个预测目标。

我使用 ChatGPT 和 Codex 辅助阅读和实现代码。AI 助手参与执行 2,000 步基线训练、三组消融和温度实验，整理日志、图表及报告。相关材料包括[基线配置](n1_task/configs/baseline.json)、[验证记录](n1_task/output/month-one/results/baseline-evals.csv)和[遮罩与梯度检查](n1_task/docs/checks.txt)。

## 复核材料

- [训练和验证数据](n1_task/input/README.md) · [手绘模型架构](n1_task/docs/architecture.jpg) · [逐步训练日志](n1_task/output/base/metrics.csv) · [四组模型的记录](n1_task/output/month-one/results/checkpoints.csv)
- [20 步短测](n1_task/output/smoke-20/metrics.csv) · [温度实验说明](n1_task/reports/technical-note.md) · [实验原始代码](n1_task/output/month-one/reproduce/original) · [绘图脚本](n1_task/output/month-one/reproduce/figures.py)

如需加载权重或对照续写样例，请下载 [Month-One-Submission.zip](https://github.com/23333ironnnnn/n1-month1/releases/download/month1-final/Month-One-Submission.zip)，解压后打开 `n1_task/README.md`。7 份权重与训练断点随项目包提供。直接克隆仓库或使用 GitHub 自动生成的 Source code 压缩包均不含权重。
