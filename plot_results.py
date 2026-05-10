import argparse
import os
from glob import glob

import matplotlib.pyplot as plt
import numpy as np


# variant key -> (display label, colour)
DISPLAY = {
    "dqn": ("DQN", "tab:blue"),
    "ddqn": ("Double DQN", "tab:orange"),
    "ddqn_per": ("Double DQN + PER", "tab:green"),
}


def load_runs(log_dir, env, variant):
    files = sorted(glob(os.path.join(log_dir, f"{env}_{variant}_seed*.npz")))
    runs = []
    for f in files:
        data = np.load(f)
        runs.append((data["steps"], data["returns"]))
    return runs


def step_function_interp(steps, returns, grid):
    """At each grid step, return the most recent completed episode's return."""
    out = np.zeros_like(grid, dtype=np.float32)
    j = 0
    last = 0.0
    for i, g in enumerate(grid):
        while j < len(steps) and steps[j] <= g:
            last = float(returns[j])
            j += 1
        out[i] = last
    return out


def smooth(x, window=20):
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    pad = window // 2
    xp = np.concatenate(
        [np.full(pad, x[0]), x, np.full(window - pad - 1, x[-1])]
    )
    return np.convolve(xp, kernel, mode="valid")


def plot_variant(ax, log_dir, env, variant, label, color, max_steps, n_grid=300):
    runs = load_runs(log_dir, env, variant)
    if not runs:
        print(f"  ! no runs found for {variant}")
        return
    grid = np.linspace(0, max_steps, n_grid)
    aligned = []
    for steps, returns in runs:
        curve = step_function_interp(steps, returns, grid)
        aligned.append(smooth(curve, window=20))
    arr = np.stack(aligned)
    mean = arr.mean(axis=0)
    sem = arr.std(axis=0) / np.sqrt(arr.shape[0])
    ax.plot(grid, mean, label=f"{label} (n={arr.shape[0]})", color=color, lw=1.8)
    ax.fill_between(grid, mean - sem, mean + sem, alpha=0.2, color=color)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="./logs")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--max_steps", type=int, default=50000)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["dqn", "ddqn", "ddqn_per"],
        help="Variants to plot (must be keys in DISPLAY)",
    )
    parser.add_argument("--out", default="comparison.png")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    for v in args.variants:
        if v not in DISPLAY:
            print(f"  ! unknown variant {v}, skipping")
            continue
        label, color = DISPLAY[v]
        plot_variant(ax, args.log_dir, args.env, v, label, color, args.max_steps)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Episode return (smoothed)")
    ax.set_title(f"{args.env}: mean ± SEM over seeds")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved: {args.out}")
