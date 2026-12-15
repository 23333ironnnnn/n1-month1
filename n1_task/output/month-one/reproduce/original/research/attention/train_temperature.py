"""Compare training the last attention layer at temperatures 1 and 2 from initialization."""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data import TokenData, sha256
from model import GPT, ModelConfig, cross_entropy
from train import device_for, learning_rate, synchronize

SEEDS = (2026, 2027, 2028)
STEPS = 100
BATCH = 4
ACCUMULATION = 4
VAL_WINDOWS = 128
VAL_SEED = 20261120
SCHEDULE = dict(steps=STEPS, warmup=10, learning_rate=3e-4, min_lr=3e-5)


@torch.inference_mode()
def measure(model, data, device):
    """Loss uses all target positions; concentration uses only the last query per head."""
    model.eval()
    rng = torch.Generator().manual_seed(VAL_SEED)
    maxima = []
    losses = []
    attn = model.blocks[-1].attention

    def record_last_query(module, inputs, scaled_q):
        x = inputs[0]
        b, t, c = x.shape
        h = attn.heads
        d = c // h
        q = scaled_q[:, -1].reshape(b, h, 1, d)
        k = attn.k_proj(x).reshape(b, t, h, d).transpose(1, 2)
        weights = ((q @ k.transpose(-1, -2)) / math.sqrt(d)).softmax(-1)
        maxima.append(weights.amax(-1).cpu().flatten())

    # The permanent temperature hook runs first, so scaled_q is exactly what attention sees.
    handle = attn.q_proj.register_forward_hook(record_last_query)
    try:
        for _ in range(VAL_WINDOWS // BATCH):
            x, y = data.batch("val", BATCH, rng, device)
            losses.append(cross_entropy(model(x), y).item())
    finally:
        handle.remove()
        model.train()
    top = torch.cat(maxima)
    return dict(val_loss=sum(losses)/len(losses), mean_top_weight=top.mean().item(),
                share_over_90=(top > .9).float().mean().item())


def run_pair_member(seed, temperature, data, cfg, device, writer, stream):
    torch.manual_seed(seed)
    model = GPT(cfg)
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().numpy().tobytes())
    model.to(device)
    if temperature != 1:
        model.blocks[-1].attention.q_proj.register_forward_hook(
            lambda module, inputs, q: q / temperature)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95),
                                  weight_decay=.1, foreach=False)
    rng = torch.Generator().manual_seed(seed + 7)
    started = time.monotonic()
    for step in range(STEPS + 1):
        if time.monotonic() - started > 150:
            raise TimeoutError(f"short-run time limit at step {step}")
        if step:
            optimizer.zero_grad(set_to_none=True)
            for _ in range(ACCUMULATION):
                x, y = data.batch("train", BATCH, rng, device)
                (cross_entropy(model(x), y) / ACCUMULATION).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=False)
            optimizer.param_groups[0]["lr"] = learning_rate(step, SCHEDULE)
            optimizer.step()
            synchronize(device)
        if step in (0, 50, STEPS):
            result = measure(model, data, device)
            writer.writerow(dict(seed=seed, temperature=temperature, step=step,
                                 initial_sha256=digest.hexdigest(), **result))
            stream.flush()
            print(seed, temperature, step, result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    device = device_for(args.device)
    torch.set_num_threads(4)
    if device.type == "cpu":
        torch.use_deterministic_algorithms(True)
    cfg = ModelConfig(norm=False)
    data = TokenData(ROOT / "data/tinystories_2m", cfg.context)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = dict(seeds=SEEDS, schedule=SCHEDULE, batch=BATCH, accumulation=ACCUMULATION,
                    model=vars(cfg), temperatures=[1, 2], val_seed=VAL_SEED, val_windows=VAL_WINDOWS,
                    device=str(device), torch=str(torch.__version__), data=data.manifest["splits"],
                    source_sha256={p.name:sha256(p) for p in [Path(__file__),ROOT/"model.py",ROOT/"train.py",ROOT/"data.py"]})
    (args.out / "config.json").write_text(json.dumps(settings, indent=2))
    with (args.out / "metrics.csv").open("x", newline="") as stream:
        fields = ["seed","temperature","step","initial_sha256","val_loss","mean_top_weight","share_over_90"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for seed in SEEDS:
            for temperature in (1, 2):
                run_pair_member(seed, temperature, data, cfg, device, writer, stream)


if __name__ == "__main__":
    main()
