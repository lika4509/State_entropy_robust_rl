"""Collect empty-grid trajectories from 60 MiniGrid checkpoints on CPU.

From the repository root, in the state_entropy_robust_rl environment:
    python "Data Analysis/minigrid_trajectories.py" --episodes 200

Use plot_minigrid_trajectories.py on the saved routes.csv to draw the figure.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "Minigrid_robust_ent"
SCRIPTS = PROJECT / "rl-starter-files" / "rl-starter-files" / "scripts"
TRAIN = SCRIPTS / "utils" / "STORAGE_20261123_030107_e3e130c7"
METHODS = {
    "Unregularized": (0.0, 0.0),
    "Policy entropy": (0.0, 0.01),
    "State + policy entropy": (0.07, 0.01),
}
SEEDS = range(1, 21)


def checkpoints(root):
    jobs = []
    for method, (beta, alpha) in METHODS.items():
        for seed in SEEDS:
            name = f"MiniGrid-EmptyEnv-v0_seed{seed}_beta_{beta}alpha_{alpha}"
            path = root / name / "status.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Check --train-dir.")
            jobs.append((method, seed, path))
    return jobs


def pose_batch(env):
    # The nominal layout never changes. Use MiniGrid's own observation encoder.
    env.reset(seed=0)
    observations = []
    for x in range(1, 9):
        for y in range(1, 9):
            for direction in range(4):
                env.agent_pos = (x, y)
                env.agent_dir = direction
                observations.append(env.gen_obs())
    env.reset(seed=0)
    return observations


def episode(env, cdf, rng, reset_seed):
    env.reset(seed=reset_seed)
    positions = [tuple(map(int, env.agent_pos))]
    actions = []
    for _ in range(env.max_steps):
        x, y = positions[-1]
        # Inverse CDF sampling of left, right, forward. Re-sample even on
        # repeated visits to the same pose. No greedy action selection.
        cutoffs = cdf[x - 1, y - 1, env.agent_dir]
        action = int(np.searchsorted(cutoffs, rng.random(), side="right"))
        _, _, done, info = env.step(action)
        actions.append(action)
        positions.append(tuple(map(int, env.agent_pos)))
        if done:
            return positions, actions, bool(info["success"])
    raise RuntimeError("MiniGrid did not signal termination at its time limit")


def record(positions, routes, edges):
    # Count moves between cells. A, A, B, B, A becomes A, B, A.
    route = tuple(cell for cell, _ in groupby(positions))
    routes[route] += 1
    # Count an undirected connection at most once per episode.
    edges.update({tuple(sorted(pair)) for pair in zip(route, route[1:])})


def evaluate(args, jobs, edges, routes):
    sys.path[:0] = [str(SCRIPTS), str(PROJECT / "torch-ac")]
    import torch
    from model import ACModel
    from utils import get_obss_preprocessor
    from utils.custom_env import EmptyEnv

    torch.set_num_threads(1)
    env = EmptyEnv(blocked=False, max_steps=200)
    try:
        space, preprocess = get_obss_preprocessor(env.observation_space)
        batch = preprocess(pose_batch(env))
        model = ACModel(space, env.action_space, use_memory=False, use_text=False).eval()
        start = perf_counter()
        with (args.output / "episodes.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method", "training_seed", "episode", "sampling_seed",
                             "success", "steps", "actions", "positions"])
            for index, (method, seed, path) in enumerate(jobs, 1):
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if checkpoint["num_frames"] != 3_000_000:
                    raise ValueError(f"Expected a 3M-frame checkpoint at {path}")
                model.load_state_dict(checkpoint["model_state"])
                with torch.inference_mode():
                    dist, _, _ = model(batch, None)
                    probs = dist.probs.numpy().astype(float).reshape(8, 8, 4, 3)
                probs /= probs.sum(axis=-1, keepdims=True)
                cdf = probs.cumsum(axis=-1)[..., :2]
                for i in range(args.episodes):
                    # Pair random streams across methods for each seed and episode.
                    rng = np.random.default_rng([args.sampling_seed, seed, i])
                    positions, actions, won = episode(env, cdf, rng, i)
                    record(positions, routes[method], edges[method])
                    writer.writerow([method, seed, i, args.sampling_seed, int(won),
                                     len(actions), json.dumps(actions), json.dumps(positions)])
                stream.flush()
                elapsed = perf_counter() - start
                print(f"{index}/{len(jobs)}  {method}, seed {seed}  "
                      f"{elapsed:.1f}s elapsed, ~{elapsed*(len(jobs)-index)/index:.0f}s left",
                      flush=True)
    finally:
        env.close()


def summarize(output, edges, routes, total):
    for filename, counts, key in [("routes", routes, "ordered_cells"),
                                  ("edges", edges, "cell_pair")]:
        with (output / f"{filename}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method", key, "episodes", "total", "percent"])
            for method, counter in counts.items():
                for item, n in counter.most_common():
                    writer.writerow([method, json.dumps(item), n, total, 100*n/total])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=800, help="episodes per checkpoint")
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--train-dir", type=Path, default=TRAIN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.sampling_seed < 0:
        parser.error("Use positive episodes and a nonnegative sampling seed.")
    jobs = checkpoints(args.train_dir)
    if args.output is None:
        args.output = HERE / "figures" / f"nominal_{args.episodes}ep_{args.sampling_seed}_cpu"
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "episodes.csv").exists():
        parser.error(f"{args.output} already contains episodes. Choose a fresh --output directory.")
    print(f"{len(jobs)*args.episodes:,} episodes -> {args.output}", flush=True)
    edges = {method: Counter() for method in METHODS}
    routes = {method: Counter() for method in METHODS}
    evaluate(args, jobs, edges, routes)
    total = args.episodes * len(SEEDS)
    summarize(args.output, edges, routes, total)
    print(f"Saved episodes.csv, routes.csv and edges.csv in {args.output}")


if __name__ == "__main__":
    main()

