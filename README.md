# SIT796 — Deep Q-learning comparison (8.1 HD)

Coursework comparing **DQN**, **Double DQN (DDQN)**, and **DDQN with prioritized experience replay (PER)** on Gymnasium environments, implemented in **TensorFlow / Keras**.

## Contents

| Item | Purpose |
|------|--------|
| `dqn_compare.py` | Train a selected variant; logs episodic returns to `logs/` as `.npz` files. |
| `plot_results.py` | Aggregate seeds and plot learning curves (e.g. `cartpole_comparison.png`, `lunarlander_comparison.png`). |
| `submit_cartpole.sh` | SLURM job: CartPole-v1, all three variants × seeds 0–9. |
| `submit_lunarlander.sh` | SLURM job: LunarLander (requires `gymnasium[box2d]`). |
| `2026_Week8Workshop_Cartpole_DQN_CartPole_v1 (1).ipynb` | Workshop notebook (CartPole DQN). |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt
```

Dependencies are listed in `requirements.txt` (`tensorflow-cpu`, `gymnasium[box2d]`, etc.). 


## Run locally

Activate the venv, then e.g.:

```bash
python dqn_compare.py --variant dqn --seed 0 --env CartPole-v1 --max_steps 50000 --log_dir ./logs
```

Variants: `dqn`, `ddqn`, `ddqn_per`.

Plot after you have `.npz` logs:

```bash
python plot_results.py --log_dir ./logs --env CartPole-v1 --max_steps 50000 --out cartpole_comparison.png
```

## Run on SLURM

From the project directory:

```bash
mkdir -p slurm_logs logs
sbatch submit_cartpole.sh
# or
sbatch submit_lunarlander.sh
```

## Repository

Remote: [https://github.com/kryscodeless/8.1HD-SIT796](https://github.com/kryscodeless/8.1HD-SIT796)
