"""Render the README figure: expert demonstrations for both robots."""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla.env import ArmEnv, expert_action  # noqa: E402

fig, ax = plt.subplots(2, 5, figsize=(12, 5.4))
for row, r in enumerate("AB"):
    e = ArmEnv(r, 3).reset()
    frames, done = [], False
    while not done:
        frames.append(e.render())
        done = e.step(expert_action(e))
    frames.append(e.render())
    for k, i in enumerate(np.linspace(0, len(frames) - 1, 5).astype(int)):
        ax[row, k].imshow(frames[i])
        ax[row, k].set_xticks([]); ax[row, k].set_yticks([])
        ax[row, k].set_title(f"t={i}", fontsize=9)
    label = "Robot A: 2-joint, action dim 3" if r == "A" else "Robot B: 4-joint, action dim 5"
    ax[row, 0].set_ylabel(f'{label}\n"{e.instruction}"', fontsize=9)
plt.suptitle("Expert demonstrations (the 64x64 observations the policy sees)", fontsize=11)
plt.tight_layout()
os.makedirs("assets", exist_ok=True)
plt.savefig("assets/env_demo.png", dpi=130)
