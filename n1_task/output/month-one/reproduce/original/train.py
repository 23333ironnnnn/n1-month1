"""训练入口：默认预算受限，完整实验需显式 --allow-long-run。"""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import numpy as np
import torch
from data import TokenData, sha256
from model import GPT, ModelConfig, cross_entropy, generate
from tokenizer import ByteTokenizer

ROOT = Path(__file__).resolve().parent
VARIANTS = {"baseline": {}, "no_residual": {"residual": False},
            "no_norm": {"norm": False}, "no_position": {"position": False}}


def device_for(name):
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("此进程无法使用 MPS；请检查运行权限/环境，或显式选择 cpu")
    return torch.device(name)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def learning_rate(step, cfg):
    # step 从 1 开始；记录的 LR 就是本次 optimizer.step 实际使用的值。
    if step <= cfg["warmup"]:
        return cfg["learning_rate"] * step / max(1, cfg["warmup"])
    progress = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["min_lr"] + 0.5 * (cfg["learning_rate"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, data, cfg, device):
    was_training = model.training
    model.eval()
    result = {}
    try:
        for split, offset in (("train", 11), ("val", 29)):
            # 每次评估用相同窗口；不消耗训练 sampler 的 RNG。
            rng = torch.Generator().manual_seed(cfg["seed"] + offset)
            losses = []
            for _ in range(cfg["eval_batches"]):
                x, y = data.batch(split, cfg["batch_size"], rng, device)
                losses.append(float(cross_entropy(model(x), y).item()))
            result[f"{split}_loss"] = sum(losses) / len(losses)
        return result
    finally:
        model.train(was_training)


def validate_config(cfg):
    t = cfg["train"]
    for key in ("steps", "batch_size", "accumulation", "eval_interval", "eval_batches"):
        if not isinstance(t[key], int) or t[key] <= 0:
            raise ValueError(f"{key} 必须为正整数")
    if not 0 <= t["warmup"] <= t["steps"]:
        raise ValueError("warmup 必须在 [0, steps] 内")
    if not 0 <= t["min_lr"] <= t["learning_rate"] or t["learning_rate"] <= 0 or t["clip"] <= 0:
        raise ValueError("学习率或 clipping 配置无效")


def run(args):
    cfg = json.loads(Path(args.config).read_text())
    cfg["model"].update(VARIANTS[args.variant])
    if args.smoke:
        cfg["train"].update(steps=20, warmup=4, accumulation=1, eval_interval=10, eval_batches=2)
    validate_config(cfg)
    t = cfg["train"]
    token_budget = t["steps"] * t["batch_size"] * t["accumulation"] * cfg["model"]["context"]
    if not args.allow_long_run and (t["steps"] > 100 or token_budget > 250_000 or args.max_seconds > 180):
        raise ValueError("超过短测预算：先审查数据和预计耗时；长训练需 --allow-long-run 并设置 --max-seconds")
    if args.max_seconds <= 0:
        raise ValueError("max-seconds 必须 > 0")
    device = device_for(args.device)
    torch.set_num_threads(4)
    random.seed(t["seed"])
    np.random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    if device.type == "cpu":
        torch.use_deterministic_algorithms(True)
    model_cfg = ModelConfig(**cfg["model"])
    data = TokenData(args.data, model_cfg.context)
    if data.manifest["vocab_size"] != model_cfg.vocab_size:
        raise ValueError("tokenizer 与模型词表大小不符")
    # 先在 CPU 初始化，使各消融在相同种子下获得相同初始参数。
    model = GPT(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"],
                                 betas=(0.9, 0.95), weight_decay=t["weight_decay"], foreach=False)
    train_rng = torch.Generator().manual_seed(t["seed"] + 7)
    start_step, seen = 0, 0
    sources = {str(f.relative_to(ROOT)): sha256(f) for f in sorted(ROOT.glob("*.py"))}
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt["config"] != cfg or ckpt["data_manifest"] != data.manifest or ckpt["source_hashes"] != sources:
            raise ValueError("resume 要求配置、数据和代码哈希完全一致；请保持原设置")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        train_rng.set_state(ckpt["train_rng"])
        torch.set_rng_state(ckpt["cpu_rng"])
        start_step, seen = ckpt["step"], ckpt["tokens_seen"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "source").mkdir()
    for rel in sources:
        shutil.copy2(ROOT / rel, out / "source" / rel)
    metadata = {"config": cfg, "variant": args.variant, "device": str(device),
                "parameters": sum(p.numel() for p in model.parameters()),
                "python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,
                "platform": platform.platform(), "data_manifest": data.manifest,
                "source_hashes": sources, "max_seconds": args.max_seconds,
                "resume": str(args.resume) if args.resume else None,
                "planned_training_tokens": token_budget, "evidence_owner": "assistant-run; not user Gate"}
    (out / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"device={device} parameters={metadata['parameters']:,} planned_tokens={token_budget:,}", flush=True)
    print(f"data={data.manifest['provenance']['source']} variant={args.variant}", flush=True)
    synchronize(device)
    started = time.perf_counter()
    train_seconds, completed, reason = 0.0, start_step, "completed"
    fields = ["step", "tokens_seen", "lr", "batch_loss", "train_loss", "val_loss", "grad_norm", "elapsed_seconds"]
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        def log(step, lr, batch_loss="", grad_norm="", eval_now=False):
            row = {"step": step, "tokens_seen": seen, "lr": lr, "batch_loss": batch_loss,
                   "grad_norm": grad_norm, "elapsed_seconds": time.perf_counter() - started}
            if eval_now:
                row.update(evaluate(model, data, t, device))
                print(f"step={step} tokens={seen} train={row['train_loss']:.4f} val={row['val_loss']:.4f} lr={lr:.6g}", flush=True)
            writer.writerow(row)
            f.flush()

        log(start_step, 0 if not start_step else learning_rate(start_step, t), eval_now=True)
        for step in range(start_step + 1, t["steps"] + 1):
            if args.stop_after_step is not None and step > args.stop_after_step:
                reason = "step_budget"
                break
            if time.perf_counter() - started >= args.max_seconds:
                reason = "time_budget"
                break
            synchronize(device)
            tick = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for _ in range(t["accumulation"]):
                x, y = data.batch("train", t["batch_size"], train_rng, device)
                loss = cross_entropy(model(x), y)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("nonfinite loss；停止并检查配置")
                batch_loss += loss.item() / t["accumulation"]
                (loss / t["accumulation"]).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"],
                                                       error_if_nonfinite=True, foreach=False).item()
            lr = learning_rate(step, t)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            synchronize(device)
            train_seconds += time.perf_counter() - tick
            seen += t["batch_size"] * t["accumulation"] * model_cfg.context
            completed = step
            log(step, lr, batch_loss, grad_norm, step % t["eval_interval"] == 0 or step == t["steps"])
        if completed != t["steps"]:
            log(completed, learning_rate(completed, t) if completed else 0, eval_now=True)
    checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg,
                  "step": completed, "tokens_seen": seen, "train_rng": train_rng.get_state(),
                  "cpu_rng": torch.get_rng_state(), "data_manifest": data.manifest, "source_hashes": sources}
    torch.save(checkpoint, out / "last.pt")
    prompt = "Once upon a time"
    ids = torch.tensor([ByteTokenizer().encode(prompt)], device=device)
    generated = generate(model, ids, 80)
    (out / "sample.txt").write_text(ByteTokenizer().decode(generated[0].tolist()) + "\n")
    speed = (seen - start_step * t["batch_size"] * t["accumulation"] * model_cfg.context) / max(train_seconds, 1e-9)
    summary = {"completed_steps": completed, "tokens_seen": seen, "stop_reason": reason,
               "elapsed_seconds": time.perf_counter() - started, "training_seconds": train_seconds,
               "training_tokens_per_second": speed,
               "note": "速度仅含训练步骤，不含评估/保存/生成；短程结果不等于语言能力或 Gate"}
    if device.type == "mps":
        summary["mps_memory_bytes_after_training"] = {
            "tensor_allocated": torch.mps.current_allocated_memory(),
            "driver_allocated_including_cache": torch.mps.driver_allocated_memory(),
            "recommended_max": torch.mps.recommended_max_memory(),
            "note": "结束时快照，不是峰值内存"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs/baseline.json"))
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p.add_argument("--variant", choices=VARIANTS, default="baseline")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-seconds", type=float, default=120)
    p.add_argument("--allow-long-run", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--stop-after-step", type=int, help="提前保存，保持原始 LR 计划；可用于断点验证")
    run(p.parse_args())


if __name__ == "__main__":
    main()
