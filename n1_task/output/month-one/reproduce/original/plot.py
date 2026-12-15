"""从真实 CSV 绘制曲线。绘图是可选依赖，训练不依赖 matplotlib。"""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="各运行目录，内含 metrics.csv")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for folder in args.runs:
        path = Path(folder)
        with (path / "metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        evals = [r for r in rows if r["val_loss"]]
        for ax, key in zip(axes[0], ("train_loss", "val_loss")):
            ax.plot([int(r["tokens_seen"]) for r in evals], [float(r[key]) for r in evals],
                    marker="o", markersize=4, label=path.name)
        axes[1, 0].plot([int(r["step"]) for r in rows], [float(r["lr"]) for r in rows], label=path.name)
        axes[1, 1].plot([int(r["step"]) for r in rows], [int(r["tokens_seen"]) for r in rows], label=path.name)
    for ax, title, xlabel, ylabel in zip(axes.flat,
            ("Train evaluation loss", "Validation loss", "Learning rate used", "Training tokens seen"),
            ("Training byte tokens seen", "Training byte tokens seen", "Optimizer step", "Optimizer step"),
            ("Cross entropy (nats / byte token)", "Cross entropy (nats / byte token)", "Learning rate", "Byte tokens")):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("GPT run evidence | points from logged measurements", fontsize=13)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
