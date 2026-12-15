"""在项目根目录运行 python config.py 查看保存的基线配置。"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "baseline.json"
DATA = ROOT / "input" / "tinystories"
WEIGHTS = ROOT / "output" / "base" / "best.pt"


# 每个消融实验只关一个开关。默认的 baseline 全保留。
VARIANTS = {
    "baseline": {},
    "no_residual": {"residual": False},
    "no_norm": {"norm": False},
    "no_position": {"position": False},
}


def read_options():
    p = argparse.ArgumentParser(description=__doc__)  # 准备一个读取命令行选项的工具。
    p.add_argument("--config", default=str(ROOT / "configs/baseline.json"))  # 登记配置文件选项，没填就用项目里的 baseline.json。
    p.add_argument("--data", required=True)      # 数据目录是必填项。
    p.add_argument("--out", required=True)       # 结果目录是必填项。
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")  # 设备可选自动、CPU 或 MPS，默认自动。
    p.add_argument("--variant", choices=VARIANTS, default="baseline")  # 登记实验版本，默认完整原版。
    p.add_argument("--smoke", action="store_true")  # 写了 --smoke 就打开短测。
    p.add_argument("--max-seconds", type=float, default=120)  # 接收时间上限，默认 120 秒。
    p.add_argument("--allow-long-run", action="store_true")  # 写了这个选项，就允许长训练通过短测预算检查。
    p.add_argument("--resume")                   # 如果要接着练，可以传上次存档的路径。
    p.add_argument("--stop-after-step", type=int, help="提前保存，保持原始 LR 计划；可用于断点验证")  # 可以提前停在指定步，但仍按原来完整的学习率计划计算。
    return p.parse_args()


def read_config(args):
    cfg = json.loads(Path(args.config).read_text())  # 按 args.config 找文件，读出 JSON，再把它变成配置字典。
    cfg["model"].update(VARIANTS[args.variant])  # 查选中的实验版本，只覆盖它要改的模型设置。
    if args.smoke:                               # 检查有没有选短测。
        cfg["train"].update(steps=20, warmup=4, accumulation=1, eval_interval=10, eval_batches=2)  # 选了短测，就改成 20 步和较小的预热、累积及评估设置。
    validate_config(cfg)                         # 检查刚整理好的设置，例如步数必须为正整数。
    t = cfg["train"]                             # 给配置里训练那部分取个短名字 t。
    token_budget = t["steps"] * t["batch_size"] * t["accumulation"] * cfg["model"]["context"]  # 算计划要处理的格数＝步数 × 每批样本数 × 累积批数 × 每段长度。
    if not args.allow_long_run and (t["steps"] > 100 or token_budget > 250_000 or args.max_seconds > 180):  # 没开长训练时，检查步数、计划格数、时间上限是否超出短测预算。
        raise ValueError("超过短测预算：先审查数据和预计耗时；长训练需 --allow-long-run 并设置 --max-seconds")  # 如果超了，报错停下并说明怎么明确开启长训练。
    if args.max_seconds <= 0:                    # 时间上限也得大于零。
        raise ValueError("max-seconds 必须 > 0")   # 时间上限为零或负数时直接报错。
    return cfg, token_budget


def validate_config(cfg):                        # 开练前检查训练配置，尽早发现填错的值。
    t = cfg["train"]                             # 从大配置表里只取出训练设置。
    for key in ("steps", "batch_size", "accumulation", "eval_interval", "eval_batches"):  # 逐个检查步数、批大小、累积批数和评估安排。
        if not isinstance(t[key], int) or t[key] <= 0:  # 上面几项都要是正整数。
            raise ValueError(f"{key} 必须为正整数")    # 提示具体哪一项填错了。
    if not 0 <= t["warmup"] <= t["steps"]:       # 预热步数不能为负，也不能超过总步数。
        raise ValueError("warmup 必须在 [0, steps] 内")  # 预热设置不合理就停止。
    if not 0 <= t["min_lr"] <= t["learning_rate"] or t["learning_rate"] <= 0 or t["clip"] <= 0:  # 核对学习率的范围，梯度裁剪上限也得为正。
        raise ValueError("学习率或 clipping 配置无效")   # 参数不合理就停止。


if __name__ == "__main__":
    print(json.dumps(json.loads(CONFIG.read_text()), indent=2))
