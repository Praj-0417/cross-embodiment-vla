"""Run the full comparison grid sequentially; runs that already have results.json are skipped.

python -m vla.sweep --seeds 0 1 2
"""
import argparse
import os
import subprocess
import sys

from .train import RUNS_DIR

CONFIGS = {
    # separate training: one model per robot
    "sep_A": ["--robots", "A", "--head", "shared"],
    "sep_B": ["--robots", "B", "--head", "shared"],
    # joint training on both robots
    "joint_shared": ["--robots", "A", "B", "--head", "shared"],
    "joint_specific": ["--robots", "A", "B", "--head", "specific"],
    # joint + future-prediction objective
    "joint_shared_future": ["--robots", "A", "B", "--head", "shared", "--future"],
    "joint_specific_future": ["--robots", "A", "B", "--head", "specific", "--future"],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--suffix", default="", help="appended to run names, e.g. _r18")
    args, extra = ap.parse_known_args()  # unknown args (e.g. --steps 15000) are passed to vla.train
    args.extra = extra
    for seed in args.seeds:
        for base in args.configs:
            name = base + args.suffix
            if os.path.exists(os.path.join(RUNS_DIR, f"{name}_s{seed}", "results.json")):
                print(f"skip {name} s{seed}", flush=True)
                continue
            cmd = [sys.executable, "-u", "-m", "vla.train", "--name", name, "--seed", str(seed)] + CONFIGS[base] + args.extra
            print(">>", " ".join(cmd), flush=True)
            rc = subprocess.call(cmd)
            print(f"<< {name} s{seed} exit {rc}", flush=True)
