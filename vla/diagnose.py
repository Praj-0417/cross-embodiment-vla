"""Re-evaluate a saved run with failure breakdown: python -m vla.diagnose joint_shared_s0 [--episodes 200]"""
import argparse
import json
import os

import torch

from .train import RUNS_DIR, evaluate
from .model import VLA

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--exec_steps", type=int, default=4)
args = ap.parse_args()
d = os.path.join(RUNS_DIR, args.run)
cfg = json.load(open(os.path.join(d, "config.json")))
m = VLA(horizon=cfg["horizon"], head_type=cfg["head"], future=cfg["future"], vision=cfg.get("vision", "scratch")).cuda()
m.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cuda"))
for r in cfg["robots"]:
    print(r, evaluate(m, r, args.episodes, "cuda", exec_steps=args.exec_steps))
