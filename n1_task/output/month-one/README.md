# Month 1 提交材料

先打开 [研究报告](research-report.pdf) 或 [文字版](report.md)。答辩时可以按 [五项索引](gate-guide.md) 跳到实跑证据。

| 图表 | PNG | PDF | 数字来源 |
|---|---|---|---|
| 训练与验证 | [查看](figures/01_baseline.png) | [打印](figures/01_baseline.pdf) | [基线逐步日志](../base/metrics.csv) |
| 三个组件的消融 | [查看](figures/02_architecture.png) | [打印](figures/02_architecture.pdf) | [终点对照](results/comparison.csv) |
| 末层注意力温度 | [查看](figures/03_temperature.png) | [打印](figures/03_temperature.pdf) | [两次分支](results/temperature.csv) |
| 四组学习曲线 | [查看](figures/04_all_runs.png) | [打印](figures/04_all_runs.pdf) | [基线](../base/metrics.csv) · [去残差](../no-residual/metrics.csv) · [去归一化](../no-norm/metrics.csv) · [去位置](../no-position/metrics.csv) |

[复现说明](reproduce/README.md)　·　[权重保留情况](results/checkpoints.csv)　·　[返回项目](../../README.md)
