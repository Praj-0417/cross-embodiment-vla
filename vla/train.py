"""Train one VLA configuration, then evaluate it with closed-loop rollouts in simulation.

python -m vla.train --name joint_shared --robots A B --head shared --seed 0
"""
import argparse
import contextlib
import csv
import json
import math
import os
import time

import numpy as np
import torch

from .data import GPUData, WORK
from .env import ArmEnv, MAX_STEPS, ROBOT_NAMES, tokenize
from .model import VLA

RUNS_DIR = os.path.join(WORK, "runs")
EVAL_SEED = 10_000  # identical evaluation episodes for every run
AMP = False  # fp32 measured faster than bf16 for this small model on an RTX 3050


def amp_ctx():
    return torch.autocast("cuda", dtype=torch.bfloat16) if AMP else contextlib.nullcontext()


@torch.no_grad()
def evaluate(model, robot, n_episodes, device, exec_steps=4, flow_steps=10):
    model.eval()
    envs = [ArmEnv(robot, seed=EVAL_SEED + i).reset() for i in range(n_episodes)]
    alive = list(range(n_episodes))
    rid = ROBOT_NAMES.index(robot)
    texts = torch.as_tensor(np.stack([tokenize(e.instruction) for e in envs]), device=device)
    while alive:
        img = torch.as_tensor(np.stack([envs[i].render() for i in alive]), device=device).permute(0, 3, 1, 2)
        st = torch.as_tensor(np.stack([envs[i].state() for i in alive]), device=device)
        rob = torch.full((len(alive),), rid, device=device, dtype=torch.long)
        with amp_ctx():
            chunk = model.sample(img, st, texts[alive], rob, steps=flow_steps).cpu().numpy()
        still = []
        for j, i in enumerate(alive):
            done = False
            for k in range(exec_steps):
                done = envs[i].step(chunk[j, k])
                if done:
                    break
            if not done:
                still.append(i)
        alive = still
    succ = np.array([e.success for e in envs], dtype=np.float64)
    steps = np.array([e.t for e in envs if e.success])
    model.train()
    return dict(success=float(succ.mean()), n=n_episodes,
                mean_steps_success=float(steps.mean()) if len(steps) else None,
                reached_target=float(np.mean([e.grasped_target or e.min_dist_target < 0.08 for e in envs])),
                grasped_target=float(np.mean([e.grasped_target for e in envs])),
                grasped_wrong_block=float(np.mean([e.grasped_wrong for e in envs])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--robots", nargs="+", default=["A", "B"])
    ap.add_argument("--head", default="shared", choices=["shared", "specific"])
    ap.add_argument("--future", action="store_true")
    ap.add_argument("--vision", default="scratch", choices=["scratch", "resnet18"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--episodes_A", type=int, default=400)
    ap.add_argument("--episodes_B", type=int, default=100)
    ap.add_argument("--eval_episodes", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=0, help="0 = only at the end")
    args = ap.parse_args()

    run_dir = os.path.join(RUNS_DIR, f"{args.name}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    data = GPUData(args.robots, args.horizon, dev, {"A": args.episodes_A, "B": args.episodes_B})
    for r in args.robots:
        print(f"robot {r}: {data.parts[r]['n_ep']} episodes, {data.parts[r]['N']} frames")
    model = VLA(horizon=args.horizon, head_type=args.head, future=args.future, vision=args.vision).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    logf = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    log = csv.writer(logf)
    log.writerow(["step", "loss", "fm", "future", "sec"])
    evals = []
    t0 = time.time()
    run = {}
    for step in range(1, args.steps + 1):
        b = data.sample(args.batch, gen)
        with amp_ctx():
            loss, logs = model.loss(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        for k, v in logs.items():
            run[k] = run.get(k, 0) + v
        if step % 200 == 0:
            avg = {k: v / 200 for k, v in run.items()}
            run = {}
            log.writerow([step, loss.item(), avg.get("fm"), avg.get("future", ""), round(time.time() - t0)])
            logf.flush()
            print(f"step {step} fm {avg['fm']:.4f}" + (f" fut {avg['future']:.4f}" if "future" in avg else "")
                  + f" | {time.time() - t0:.0f}s", flush=True)
        if args.eval_every and step % args.eval_every == 0 and step < args.steps:
            e = {r: evaluate(model, r, 50, dev)["success"] for r in args.robots}
            evals.append({"step": step, **e})
            print(f"  quick eval @ {step} (50 eps): {e}", flush=True)

    torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    results = {"config": vars(args), "train_sec": round(time.time() - t0), "intermediate": evals, "eval": {}}
    for r in args.robots:
        results["eval"][r] = evaluate(model, r, args.eval_episodes, dev)
        print(f"FINAL robot {r}: success {results['eval'][r]['success']:.3f} over {args.eval_episodes} episodes")
    json.dump(results, open(os.path.join(run_dir, "results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
