"""TinyStories 训练。先看 train_step 学一次怎么练，再看 run 怎样重复。"""
import csv
import json
import math
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from config import ROOT, VARIANTS, read_options, read_config
from data import TokenData, sha256
from model import GPT, ModelConfig, cross_entropy, generate
from tokenizer import ByteTokenizer


def train_step(model, optimizer, data, settings, rng, device, step):
    """一次更新。正式训练攒 4 小批的梯度，短测只用 1 小批。"""
    batch_size = settings["batch_size"]     # 每小批取几段故事
    batches = settings["accumulation"]      # 攒几批才改一次参数

    model.train()                           # 进入训练模式
    optimizer.zero_grad(set_to_none=True)   # 清掉上一步的梯度
    average_loss = 0.0                      # 记录这一步的平均损失

    for _ in range(batches):
        x, y = data.batch("train", batch_size, rng, device)  # 取输入和答案
        logits = model(x)                   # 给每格的 257 个候选打分
        loss = cross_entropy(logits, y)     # 和正确答案比较

        if not torch.isfinite(loss).item():
            raise FloatingPointError("损失无效，停止训练")

        share = loss / batches              # 正式训练中，每批占四分之一
        share.backward()                    # 算梯度，累加到模型参数上
        average_loss += loss.item() / batches  # 只记数字，供日志使用

    # 下面已经走出小批循环。梯度过大时先按比例缩小。
    grad_norm = clip_grad_norm_(
        model.parameters(), settings["clip"], error_if_nonfinite=True, foreach=False
    )
    lr = learning_rate(step, settings)      # 这一步用多大的学习率
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()                        # 到这里才改一次模型参数
    return average_loss, grad_norm.item(), lr


@torch.no_grad()
def evaluate(model, data, cfg, device):
    """检查训练集和验证集的平均损失。每次检查抽相同的题。"""
    was_training = model.training
    model.eval()
    result = {}
    try:
        for split, offset in (("train", 11), ("val", 29)):
            rng = torch.Generator().manual_seed(cfg["seed"] + offset)
            losses = []
            for _ in range(cfg["eval_batches"]):
                x, y = data.batch(split, cfg["batch_size"], rng, device)
                logits = model(x)
                loss = cross_entropy(logits, y)
                losses.append(loss.item())
            result[split + "_loss"] = sum(losses) / len(losses)
        return result
    finally:
        model.train(was_training)           # 检查完恢复原来的模式


def run(args):
    """准备模型和数据，反复执行 train_step，最后保存并续写。"""
    cfg, token_budget = read_config(args)   # 选择原版或消融，核对预算
    t = cfg["train"]
    device = device_for(args.device)
    set_seed(t["seed"], device)

    model_cfg = ModelConfig(**cfg["model"])
    data = TokenData(args.data, model_cfg.context)
    if data.manifest["vocab_size"] != model_cfg.vocab_size:
        raise ValueError("数据和模型的词表大小不一致")

    model = GPT(model_cfg).to(device)       # 按配置建 GPT
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t["learning_rate"], betas=(0.9, 0.95),
        weight_decay=t["weight_decay"], foreach=False
    )
    rng = torch.Generator().manual_seed(t["seed"] + 7)  # 单独用来抽训练样本
    sources = {f.name: sha256(f) for f in sorted(ROOT.glob("*.py"))}
    start_step, seen = 0, 0
    if args.resume:
        start_step, seen = restore(args.resume, model, optimizer, rng, cfg, data, sources)

    out = prepare_output(args, cfg, device, model, data, sources, token_budget)
    tokens_per_step = t["batch_size"] * t["accumulation"] * model_cfg.context
    synchronize(device)
    started = time.perf_counter()
    train_seconds = 0.0
    completed = start_step
    reason = "completed"

    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()

        def log(step, lr, batch_loss="", grad_norm="", eval_now=False):
            row = {"step": step, "tokens_seen": seen, "lr": lr,
                   "batch_loss": batch_loss, "grad_norm": grad_norm,
                   "elapsed_seconds": time.perf_counter() - started}
            if eval_now:
                row.update(evaluate(model, data, t, device))
                print(f"step={step} tokens={seen} train={row['train_loss']:.4f} "
                      f"val={row['val_loss']:.4f} lr={lr:.6g}", flush=True)
            writer.writerow(row)
            file.flush()

        lr = learning_rate(start_step, t) if start_step else 0
        log(start_step, lr, eval_now=True)  # 开练前先测一遍
        for step in range(start_step + 1, t["steps"] + 1):
            if args.stop_after_step is not None and step > args.stop_after_step:
                reason = "step_budget"
                break
            if time.perf_counter() - started >= args.max_seconds:
                reason = "time_budget"
                break

            synchronize(device)
            tick = time.perf_counter()
            loss, norm, lr = train_step(model, optimizer, data, t, rng, device, step)
            synchronize(device)
            train_seconds += time.perf_counter() - tick
            seen += tokens_per_step
            completed = step
            check_now = step % t["eval_interval"] == 0 or step == t["steps"]
            log(step, lr, loss, norm, eval_now=check_now)

        if completed != t["steps"]:
            log(completed, lr, eval_now=True)  # 提前停下也测一次

    checkpoint = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "config": cfg, "step": completed, "tokens_seen": seen,
        "train_rng": rng.get_state(), "cpu_rng": torch.get_rng_state(),
        "data_manifest": data.manifest, "source_hashes": sources
    }
    torch.save(checkpoint, out / "last.pt")  # 保存权重和训练进度
    tokenizer = ByteTokenizer()
    prompt = tokenizer.encode("Once upon a time")
    ids = torch.tensor([prompt], device=device)
    generated = generate(model, ids, 80)      # 续写 80 格
    story = tokenizer.decode(generated[0].tolist())
    (out / "sample.txt").write_text(story + "\n")
    new_tokens = (completed - start_step) * tokens_per_step
    save_summary(out, completed, seen, reason, started, train_seconds, new_tokens, device)


# 下方负责学习率、设备、读写存档。上面的训练和验证调用这些函数。
def learning_rate(step, cfg):
    peak = cfg["learning_rate"]
    warmup = cfg["warmup"]
    if step <= warmup:
        return peak * step / max(1, warmup)  # 预热时一点点升高
    progress = (step - warmup) / max(1, cfg["steps"] - warmup)
    distance = peak - cfg["min_lr"]
    return cfg["min_lr"] + 0.5 * distance * (1 + math.cos(math.pi * progress))


def set_seed(seed, device):
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cpu":
        torch.use_deterministic_algorithms(True)


def device_for(name):                            # 根据启动选项决定用 CPU 还是 Mac GPU。
    if name == "auto":                           # 如果选择自动，先判断 Mac 的 GPU 能不能用。
        name = "mps" if torch.backends.mps.is_available() else "cpu"  # PyTorch 可以用 MPS 就选它，否则选 CPU。
    if name == "mps" and not torch.backends.mps.is_available():  # 如果明确选 MPS，但当前环境用不了，就进下一行。
        raise RuntimeError("此进程无法使用 MPS；请检查运行权限/环境，或显式选择 cpu")  # 报错停下，提示检查环境或明确改用 CPU。
    return torch.device(name)                    # 把设备名字转成 PyTorch 要的设备对象。


def synchronize(device):                         # 定义一个等设备完成已交付任务的函数。
    if device.type == "mps":                     # 只有在 Mac GPU 上需要执行下一行的等待。
        torch.mps.synchronize()                  # 等已提交的计算都做完，好准确记录训练耗时。


def restore(path, model, optimizer, rng, cfg, data, sources):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)  # 把存档先读到 CPU。
    if ckpt["config"] != cfg or ckpt["data_manifest"] != data.manifest or ckpt["source_hashes"] != sources:  # 对照配置、数据清单和源码的指纹。
        raise ValueError("resume 要求配置、数据和代码哈希完全一致；请保持原设置")  # 有任何一项对不上，就拒绝从该存档接着跑。
    model.load_state_dict(ckpt["model"])     # 把以前练出来的模型权重装回去。
    optimizer.load_state_dict(ckpt["optimizer"])  # 把优化器的历史状态装回去。
    rng.set_state(ckpt["train_rng"])   # 恢复抽训练题的随机数进度。
    torch.set_rng_state(ckpt["cpu_rng"])     # 恢复 CPU 上 PyTorch 的随机数状态。
    return ckpt["step"], ckpt["tokens_seen"]


FIELDS = ["step", "tokens_seen", "lr", "batch_loss", "train_loss", "val_loss",
          "grad_norm", "elapsed_seconds"]


def prepare_output(args, cfg, device, model, data, sources, token_budget):
    out = Path(args.out)                         # 把用户指定的输出位置变成文件路径。
    out.mkdir(parents=True, exist_ok=False)      # 建一个新结果目录，已有目录就报错。
    (out / "source").mkdir()                     # 在结果目录里建 source 文件夹。
    for rel in sources:                          # 逐个遍历这次要记录的源文件。
        shutil.copy2(ROOT / rel, out / "source" / rel)  # 把源码复制进去，方便以后查当时实际用了什么代码。
    metadata = {"config": cfg, "variant": args.variant, "device": str(device),  # 汇总配置、实验版本和设备。
                "parameters": sum(p.numel() for p in model.parameters()),  # 数出模型所有参数的个数。
                "python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,  # 记录 Python 和两个库的版本。
                "platform": platform.platform(), "data_manifest": data.manifest,  # 保留系统信息和数据清单。
                "source_hashes": sources, "max_seconds": args.max_seconds,  # 记录源码指纹和时间预算。
                "resume": str(args.resume) if args.resume else None,  # 记下从哪个存档接着练，从头开始则留空。
                "planned_training_tokens": token_budget, "evidence_owner": "assistant-run; not user Gate"}  # 记录预计处理的编号数和运行归属标记。
    (out / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")  # 把这些信息保存为 run.json。
    print(f"device={device} parameters={metadata['parameters']:,} planned_tokens={token_budget:,}", flush=True)  # 显示设备、参数量和计划处理的编号数。
    print(f"data={data.manifest['provenance']['source']} variant={args.variant}", flush=True)  # 显示数据来源和实验版本。
    return out


def save_summary(out, completed, seen, reason, started, train_seconds, new_tokens, device):
    speed = new_tokens / max(train_seconds, 1e-9)
    summary = {"completed_steps": completed, "tokens_seen": seen, "stop_reason": reason,  # 记录完成步数、已处理的位置数和停止原因。
               "elapsed_seconds": time.perf_counter() - started, "training_seconds": train_seconds,  # 分别记录总耗时和纯训练耗时。
               "training_tokens_per_second": speed,  # 保存每秒处理了多少个位置。
               "note": "速度仅含训练步骤，不含评估/保存/生成；短程结果不等于语言能力或 Gate"}  # 注明统计范围，短测只能说明程序能跑通。
    if device.type == "mps":                     # 如果用 Mac 的 GPU，继续查内存。
        summary["mps_memory_bytes_after_training"] = {  # 在总结里添加一份结束时的内存记录。
            "tensor_allocated": torch.mps.current_allocated_memory(),  # 记录当前张量占用的内存。
            "driver_allocated_including_cache": torch.mps.driver_allocated_memory(),  # 记录驱动占用的内存。
            "recommended_max": torch.mps.recommended_max_memory(),  # 读取设备建议的内存上限。
            "note": "结束时快照，不是峰值内存"}              # 提醒这是结束时的值，未必是最高值。
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")  # 把这次总结写到 summary.json。
    print(json.dumps(summary, ensure_ascii=False), flush=True)  # 在终端显示总结。


if __name__ == "__main__":
    run(read_options())
