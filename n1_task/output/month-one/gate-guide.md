# Month 1 验收证据 ｜ 沈欣雨

按 [TA 评估反馈标准](https://lh9emykotk.feishu.cn/docx/LVTzd3oMIoNrS5xnQuXcaLkpnwh) 整理。以下列出可复核的事实，实际掌握程度由现场说明和操作确认。

### 1　完整训练流程

[训练故事](../../input/tinystories/训练故事.txt) 和 [验证故事](../../input/tinystories/验证故事.txt) 分开取样。前者用于更新参数，后者只检查。训练后保存状态，再从权重续写。

[预处理](../../data.py#L25) · [开始训练](../../train.py#L75) · [验证](../../train.py#L55) · [存档](../../train.py#L150) · [载入再生成](../../generate.py) · [本人短测](../smoke-20/metrics.csv)

### 2　项目与运行结果

[配置](../base/run.json) · [原始日志](../base/log.txt) · [训练和验证曲线](figures/01_baseline.png) · [生成原文](../base/sample.txt) · [短报告](research-report.pdf) · [本地复核](reproduce/README.md)

output/base/last.pt 保存完整断点，best.pt 保存最低验证损失所在步的推理权重。两者对应第 2,000 步。文件为二进制，用复核脚本查看。

### 3　结合代码说明学习过程

[真实样本、张量形状和算例](../../lesson/one-example.md) · [注意力](../../model.py#L55) · [交叉熵](../../model.py#L127) · [梯度累积](../../train.py#L31) · [参数更新](../../train.py#L50) · [重建初值与最终参数](results/parameters.csv)

### 4　一处实际修改

[修改位置](../../configs/branch_b.json) · [运行前预测](../../reports/technical-note.md) · [A](../temperature/2026/A.json) · [B](../temperature/2026/B.json) · [更换种子的结果](figures/03_temperature.png)

### 5　简单对照实验

[相同初始状态](results/initialization_check.json) · [预算核对](results/verification.json) · [同一步的验证损失](results/comparison.csv) · [每组最低分所在步](results/checkpoints.csv)


[个人贡献与 AI 协助范围](report.md) · [温度实验与局限](../../reports/technical-note.md)
