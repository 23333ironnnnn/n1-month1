"""依次运行 baseline + 三个单变量消融；默认仅 20 步连通性测试。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from train import ROOT, VARIANTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p.add_argument("--config", default=str(ROOT / "configs/baseline.json"))
    p.add_argument("--full", action="store_true")
    p.add_argument("--allow-long-run", action="store_true")
    p.add_argument("--max-seconds-per-run", type=float, default=120)
    args = p.parse_args()
    if args.full and not args.allow_long_run:
        p.error("完整消融需先核对预算，再显式 --allow-long-run")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for variant in VARIANTS:
        run_dir = out / variant
        cmd = [sys.executable, str(ROOT / "train.py"), "--config", args.config,
               "--data", args.data, "--out", str(run_dir), "--device", args.device,
               "--variant", variant, "--max-seconds", str(args.max_seconds_per_run)]
        if not args.full:
            cmd.append("--smoke")
        if args.allow_long_run:
            cmd.append("--allow-long-run")
        print("Running", variant, flush=True)
        with (out / f"{variant}.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        metrics = list(csv.DictReader((run_dir / "metrics.csv").open()))
        final = [r for r in metrics if r["val_loss"]][-1]
        summary = json.loads((run_dir / "summary.json").read_text())
        rows.append({"variant": variant, "step": final["step"], "tokens_seen": final["tokens_seen"],
                     "train_loss": final["train_loss"], "val_loss": final["val_loss"],
                     "stop_reason": summary["stop_reason"]})
    # 时间上限可能造成步数不等，此时绝不把最终 loss 直接当受控比较结论。
    comparable = len({r["tokens_seen"] for r in rows}) == 1 and all(r["stop_reason"] == "completed" for r in rows)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "comparison_status.json").write_text(json.dumps({
        "matched_token_budget": comparable, "mode": "full" if args.full else "smoke",
        "interpretation": "单种子；短测不构成正式消融结论。正式报告应重复种子并报告波动。"}, indent=2, ensure_ascii=False))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
