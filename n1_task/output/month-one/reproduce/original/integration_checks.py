"""CPU 集成验证：复现、断点续训、日志计数、预算保护与数据校验。"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import torch
from data import TokenData
from train import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(ROOT / "data/fixture"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="week1-gpt-check-") as tmp:
        tmp = Path(tmp)
        config = json.loads((ROOT / "configs/baseline.json").read_text())
        config["model"].update(width=24, heads=3, layers=2, context=8)
        config["train"].update(steps=4, warmup=1, batch_size=2, accumulation=2,
                               eval_interval=2, eval_batches=2)
        config_path = tmp / "micro.json"
        config_path.write_text(json.dumps(config))

        def train(name, extra=()):
            cmd = [sys.executable, str(ROOT / "train.py"), "--config", str(config_path),
                   "--data", args.data, "--out", str(tmp / name), "--device", "cpu", *extra]
            result = subprocess.run(cmd, text=True, capture_output=True)
            if result.returncode:
                raise AssertionError(result.stdout + result.stderr)
            return torch.load(tmp / name / "last.pt", map_location="cpu", weights_only=True)

        full = train("full")
        repeated = train("repeated")
        partial = train("partial", ["--stop-after-step", "2"])
        assert partial["step"] == 2
        resumed = train("resumed", ["--resume", str(tmp / "partial/last.pt")])
        for other in (repeated, resumed):
            assert other["step"] == 4 and other["tokens_seen"] == 128
            for key, value in full["model"].items():
                torch.testing.assert_close(value, other["model"][key], rtol=0, atol=0)
            torch.testing.assert_close(full["train_rng"], other["train_rng"], rtol=0, atol=0)
        metrics = list(csv.DictReader((tmp / "full/metrics.csv").open()))
        assert [int(r["tokens_seen"]) for r in metrics] == [0, 32, 64, 96, 128]
        assert float(metrics[0]["val_loss"]) > 0 and float(metrics[-1]["val_loss"]) > 0
        print("PASS: CPU repeat and 2+2 resumed weights are bit-exact; tokens_seen excludes eval")

        result = subprocess.run([sys.executable, str(ROOT / "train.py"), "--data", args.data,
                                 "--out", str(tmp / "forbidden")], capture_output=True, text=True)
        assert result.returncode != 0 and "超过短测预算" in result.stderr
        assert not (tmp / "forbidden").exists()
        print("PASS: default 2000-step config refuses unapproved long run")

        damaged = tmp / "damaged"
        shutil.copytree(args.data, damaged)
        with (damaged / "train.bin").open("r+b") as f:
            f.write(b"\xff\xff")
        try:
            TokenData(damaged, 8)
        except ValueError as error:
            assert "哈希" in str(error)
        else:
            raise AssertionError("tampered data accepted")
        print("PASS: tampered dataset is rejected")
    print("Assistant integration checks passed; not a learner Gate result.")


if __name__ == "__main__":
    main()
