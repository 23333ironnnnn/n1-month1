"""VS Code 直接点运行：仅做一次有预算限制的短测，自动使用新输出目录。"""
from datetime import datetime
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    data = ROOT / "data/tinystories_2m"
    if not data.exists():
        data = ROOT / "data/fixture"
        if not data.exists():
            subprocess.run([sys.executable, str(ROOT / "data.py"), "--source", "fixture",
                            "--out", str(data)], check=True)
    out = ROOT / "runs" / ("review_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    subprocess.run([sys.executable, str(ROOT / "train.py"), "--data", str(data),
                    "--out", str(out), "--smoke", "--max-seconds", "120"], check=True)
    print("本次短测保存在:", out)
