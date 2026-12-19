"""Aggregate results.json files into a mean ± std table (per config, per robot) -> results/summary.md"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from .train import RUNS_DIR

ORDER = ["sep_A", "sep_B", "joint_shared", "joint_specific", "joint_shared_future", "joint_specific_future"]


def main():
    acc = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(os.path.join(RUNS_DIR, "*", "results.json")):
        r = json.load(open(f))
        name = r["config"]["name"]
        for robot, e in r["eval"].items():
            acc[name][robot].append(e["success"])
    names = [n for n in ORDER if n in acc] + sorted(n for n in acc if n not in ORDER)
    lines = ["| config | robot A success | robot B success | seeds |", "|---|---|---|---|"]
    for n in names:
        cells = []
        for robot in "AB":
            v = acc[n].get(robot)
            cells.append(f"{100 * np.mean(v):.1f} ± {100 * np.std(v):.1f}" if v else "–")
        seeds = max(len(v) for v in acc[n].values())
        lines.append(f"| {n} | {cells[0]} | {cells[1]} | {seeds} |")
    out = "\n".join(lines)
    print(out)
    os.makedirs("results", exist_ok=True)
    open(os.path.join("results", "summary.md"), "w").write(
        "Success rate (%) over 200 fixed evaluation episodes per robot; mean ± std across seeds.\n\n" + out + "\n")


if __name__ == "__main__":
    main()
