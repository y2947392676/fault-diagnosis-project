from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(script_name: str):
    cmd = [sys.executable, script_name]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    run(str(base / "inspect_dataset.py"))
    run(str(base / "train_cv.py"))
    run(str(base / "train_full_and_predict.py"))