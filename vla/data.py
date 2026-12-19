"""Generate scripted demonstrations and load them onto the GPU for training."""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .env import ArmEnv, MAX_ACTION_DIM, ACTION_DIM, ROBOT_NAMES, expert_action, tokenize

WORK = os.environ.get("VLA_WORK", os.path.join(os.path.expanduser("~"), "vla_work"))
DATA_DIR = os.path.join(WORK, "data")


def generate(robot, n_episodes, seed, noise=0.3, noise_prob=0.3, grip_flip_prob=0.04):
    """Roll out the expert with injected action noise (DART-style); record clean labels."""
    env = ArmEnv(robot, seed=seed)
    rng = np.random.default_rng(seed + 1)
    imgs, states, actions, texts, ep_ids = [], [], [], [], []
    kept, tried = 0, 0
    while kept < n_episodes:
        tried += 1
        env.reset()
        ei, es, ea = [], [], []
        done = False
        flip_left = 0  # remaining steps of an injected gripper mistake
        g = ACTION_DIM[robot] - 1
        while not done:
            ei.append(env.render())
            es.append(env.state())
            a = expert_action(env)
            ea.append(a)
            exec_a = a.copy()
            if rng.random() < noise_prob:
                exec_a[:g] = np.clip(exec_a[:g] + rng.normal(0, noise, g), -1, 1)
            # gripper mistakes (premature close / accidental drop) so demos contain recoveries;
            # labels stay the expert's corrective action
            if flip_left == 0 and rng.random() < grip_flip_prob:
                flip_left = int(rng.integers(2, 7))
            if flip_left > 0:
                exec_a[g] = -a[g]
                flip_left -= 1
            done = env.step(exec_a)
        if not env.success:
            continue
        imgs += ei; states += es; actions += ea
        texts += [tokenize(env.instruction)] * len(ei)
        ep_ids += [kept] * len(ei)
        kept += 1
    print(f"robot {robot}: kept {kept}/{tried} episodes, {len(imgs)} frames")
    return dict(images=np.stack(imgs), states=np.stack(states), actions=np.stack(actions),
                texts=np.stack(texts), ep=np.array(ep_ids, dtype=np.int64))


class GPUData:
    """All frames for the chosen robots live on the GPU; batches are sampled with no loader."""

    def __init__(self, robots, horizon, device, n_episodes=None):
        self.robots, self.H, self.device = robots, horizon, device
        self.parts = {}
        for r in robots:
            d = np.load(os.path.join(DATA_DIR, f"robot_{r}.npz"))
            ep = d["ep"]
            if n_episodes and n_episodes.get(r):
                keep = ep < n_episodes[r]
                d = {k: d[k][keep] for k in d.files}
                ep = d["ep"]
            N = len(ep)
            # action chunk t..t+H-1 inside the episode; past the end: idle (zero joints, gripper open)
            idx = np.arange(N)[:, None] + np.arange(horizon)[None]
            idx_c = np.minimum(idx, N - 1)
            valid = (idx < N) & (ep[idx_c] == ep[:, None])
            idle = np.zeros(MAX_ACTION_DIM, dtype=np.float32)
            idle[ACTION_DIM[r] - 1] = -1.0
            chunks = np.where(valid[..., None], d["actions"][idx_c], idle)
            # future frame index: t+H clamped to the episode's last frame
            last = np.zeros(N, dtype=np.int64)
            for e in np.unique(ep):
                w = np.where(ep == e)[0]
                last[w] = w[-1]
            fut = np.minimum(np.arange(N) + horizon, last)
            amask = np.zeros(MAX_ACTION_DIM, dtype=np.float32)
            amask[: ACTION_DIM[r]] = 1
            t = lambda x, dt=None: torch.as_tensor(x, dtype=dt).to(device)
            self.parts[r] = dict(
                images=t(d["images"]).permute(0, 3, 1, 2).contiguous(),
                states=t(d["states"], torch.float32), chunks=t(chunks, torch.float32),
                texts=t(d["texts"]), future=t(fut), amask=t(amask), N=N,
                rid=ROBOT_NAMES.index(r), n_ep=int(ep.max()) + 1)

    def sample(self, batch_size, gen):
        out = {k: [] for k in ["img", "state", "chunk", "text", "future", "amask", "robot"]}
        per = batch_size // len(self.robots)
        for r in self.robots:
            p = self.parts[r]
            i = torch.randint(0, p["N"], (per,), device=self.device, generator=gen)
            out["img"].append(p["images"][i])
            out["state"].append(p["states"][i])
            out["chunk"].append(p["chunks"][i])
            out["text"].append(p["texts"][i])
            fut = p["images"][p["future"][i]].float() / 255.0
            out["future"].append(F.avg_pool2d(fut, 4))
            out["amask"].append(p["amask"].expand(per, -1))
            out["robot"].append(torch.full((per,), p["rid"], device=self.device, dtype=torch.long))
        return {k: torch.cat(v) for k, v in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes_A", type=int, default=400)
    ap.add_argument("--episodes_B", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)
    for r, n, s in [("A", args.episodes_A, args.seed), ("B", args.episodes_B, args.seed + 100)]:
        t0 = time.time()
        d = generate(r, n, s)
        np.savez_compressed(os.path.join(DATA_DIR, f"robot_{r}.npz"), **d)
        print(f"  saved in {time.time() - t0:.0f}s")
