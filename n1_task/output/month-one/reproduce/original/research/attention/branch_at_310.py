"""Prepare the shared checkpoint and run each pre-registered arm from it."""
import argparse
import json
import time
from pathlib import Path

import torch

from train_temperature import (
    GPT, ModelConfig, ROOT, TokenData, VAL_SEED, VAL_WINDOWS, cross_entropy,
    device_for, learning_rate, measure, sha256, synchronize,
)

SPLIT = 310
END = 360
DEFAULT_OUT = ROOT / "runs/attention_branch_310_s2026"
SETTINGS = Path(__file__).with_name("branch_b.json")


def train_steps(model, optimizer, rng, data, device, config, first, last):
    started = time.monotonic()
    model.train()
    for step in range(first, last + 1):
        if time.monotonic() - started > 220:
            raise TimeoutError(f"Stopped at step {step - 1}")
        optimizer.zero_grad(set_to_none=True)
        for _ in range(config["accumulation"]):
            x, y = data.batch("train", config["batch_size"], rng, device)
            loss = cross_entropy(model(x), y)
            (loss / config["accumulation"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"], error_if_nonfinite=True, foreach=False)
        optimizer.param_groups[0]["lr"] = learning_rate(step, config)
        optimizer.step()
        synchronize(device)


def write_json(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "A", "B"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--seed", type=int, help="Override the training seed for prepare; specify a fresh --out.")
    args = parser.parse_args()
    if args.seed is not None and (args.stage != "prepare" or args.out == DEFAULT_OUT):
        parser.error("--seed requires prepare and a fresh --out directory")
    temperature = 1
    if args.stage == "B":
        temperature = json.loads(SETTINGS.read_text())["last_layer_temperature"]
        if temperature != 2:
            parser.error("按事前方案，B 组需要在 branch_b.json 将温度从 1 改为 2。")

    output = args.out
    checkpoint = output / "shared_step310.pt"
    device = device_for(args.device)
    torch.set_num_threads(4)
    if args.stage == "prepare":
        config = json.loads((ROOT / "runs/controlled_2000_20261118/no_norm/run.json").read_text())["config"]
        if args.seed is not None:
            config["train"]["seed"] = args.seed
        output.mkdir(parents=True, exist_ok=False)
    else:
        if (output / f"{args.stage}.json").exists():
            raise FileExistsError(f"{args.stage} already recorded")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["device"] != str(device) or state["torch_version"] != str(torch.__version__):
            raise ValueError("Run both arms on the checkpoint's device and PyTorch version")
        config = state["config"]
    t = config["train"]
    torch.manual_seed(t["seed"])
    model = GPT(ModelConfig(**config["model"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], betas=(.9,.95),
                                  weight_decay=t["weight_decay"], foreach=False)
    rng = torch.Generator().manual_seed(t["seed"] + 7)
    data = TokenData(ROOT / "data/tinystories_2m", model.cfg.context)
    if args.stage == "prepare":
        train_steps(model, optimizer, rng, data, device, t, 1, SPLIT)
        before = measure(model, data, device)
        temp = checkpoint.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng.get_state(),
                        config=config, device=str(device), torch_version=str(torch.__version__)), temp)
        temp.replace(checkpoint)
        write_json(output / "shared.json", dict(step=SPLIT, metrics=before, checkpoint_sha256=sha256(checkpoint),
                                                config=config, data=data.manifest["splits"], val_seed=VAL_SEED,
                                                val_windows=VAL_WINDOWS, device=str(device), torch=str(torch.__version__)))
        print("shared", before, flush=True)
        return

    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    rng.set_state(state["rng"])
    shared = json.loads((output / "shared.json").read_text())
    if sha256(checkpoint) != shared["checkpoint_sha256"] or data.manifest["splits"] != shared["data"]:
        raise ValueError("Shared checkpoint or data changed")
    if temperature != 1:
        model.blocks[-1].attention.q_proj.register_forward_hook(lambda module, inputs, q: q / temperature)
    start_metrics = measure(model, data, device)
    train_steps(model, optimizer, rng, data, device, t, SPLIT + 1, END)
    end_metrics = measure(model, data, device)
    write_json(output / f"{args.stage}.json", dict(temperature=temperature, checkpoint_sha256=shared["checkpoint_sha256"],
                                                  step310=start_metrics, step360=end_metrics))
    print(args.stage, start_metrics, end_metrics, flush=True)


if __name__ == "__main__":
    main()
