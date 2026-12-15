# 从解压到复核

在解压后的 n1_task 目录打开终端。以下命令都从此目录执行。已附处理好的数据和权重，不必下载故事或重新训练。原机为 Apple Silicon，Python 3.15.2、PyTorch 2.15.0、NumPy 2.5.5。推荐单独使用虚拟环境。

## 1　查看参数与复核现有结果

```sh
python -X utf8 config.py
python -X utf8 output/month-one/reproduce/verify.py
```

以上只用标准库，检查数据文件指纹、基线源码、四组步数和日志。下面的命令需要安装训练依赖。已配好环境可跳过第一行。

```sh
python -m pip install -r requirements.txt
python -X utf8 generate.py
python -X utf8 output/month-one/reproduce/verify.py --model
```

- generate 默认从 Once upon a time 开始，使用保存的基线权重。可加 `--prompt "One day"` 自选开头。
- verify 载入四组终点断点，核对已有的 best.pt，比较续写与 [sample.txt](../../base/sample.txt)。环境变化可能影响采样。
- 原始逐步记录是 metrics.csv。log.txt 方便读验证节点。四组均附 last.pt。只有基线与去位置组在最低验证损失那一步留有推理权重，命名为 best.pt。其余两组的最低点见 [清单](../results/checkpoints.csv)。

## 2　从头运行

复跑一律使用新目录。第一条是 20 步流程检查，第二条是原设备上的 2,000 步正式训练，时间上限 900 秒。

```sh
python -X utf8 train.py --data input/tinystories --out output/replay-smoke --device cpu --smoke
python -X utf8 train.py --data input/tinystories --out output/replay-base --device mps --allow-long-run --max-seconds 900
```

消融在第二条后追加 `--variant no_residual`、`--variant no_norm` 或 `--variant no_position` 中的一项，每次换一个输出目录。没有 MPS 可用 CPU 检查流程，设备不同或提前超时应单独注明。训练脚本会写入完整断点 last.pt。可用 python generate.py --checkpoint output/replay-smoke/last.pt 查看短测续写。

### 末层温度

```sh
python -X utf8 output/month-one/reproduce/original/research/attention/branch_at_310.py prepare --out output/replay-temperature --device mps
python -X utf8 output/month-one/reproduce/original/research/attention/branch_at_310.py A --out output/replay-temperature --device mps
python -X utf8 output/month-one/reproduce/original/research/attention/branch_at_310.py B --out output/replay-temperature --device mps
```

第一条从头训练到第 310 步，后两条分别续跑到 360 步。第二次对照把三条命令的输出目录一起换新，仅在 prepare 命令后追加 `--seed 2027`。实际读取的 [B 配置](original/research/attention/branch_b.json) 与根目录 configs 下的展示副本相同。

## 3　从日志重画图表

```sh
python -m pip install Pillow reportlab
python -X utf8 output/month-one/reproduce/figures.py
```

此操作会更新 figures 下的四张 PNG 与对应 PDF。若系统没有中文字体，请先将 CJK_FONT 指向本机中文字体文件。

## 源码和边界

根目录核心代码保留了训练逻辑并加了中文注释。原始文件指纹请对照 [original](original) 和 [run.json](../../base/run.json)。拆分训练步骤、简化代码和添加注释会改变源码指纹，原断点的严格续训检查需要当时的源码。

[返回验收索引](../gate-guide.md)
