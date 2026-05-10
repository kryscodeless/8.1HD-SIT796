#!/bin/bash
#SBATCH --job-name=dqn_lunar
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

# LunarLander Q3 — requires gymnasium[box2d] 


set -euo pipefail
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "$SCRIPT_DIR"
mkdir -p slurm_logs logs

if [[ -f "$SCRIPT_DIR/.venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "$SCRIPT_DIR/.venv/bin/activate"
else
  echo "ERROR: $SCRIPT_DIR/.venv not found. From repo: python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

export TF_CPP_MIN_LOG_LEVEL=2

if ! python -c "import gymnasium as gym; gym.make('LunarLander-v3'); import tensorflow" 2>/dev/null; then
  echo "ERROR: venv missing deps or LunarLander-v3 unavailable. Install: .venv/bin/pip install -r $SCRIPT_DIR/requirements.txt  (needs gymnasium[box2d])" >&2
  exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

ENV_NAME="LunarLander-v3"
VARIANTS=(dqn ddqn_per)

for VARIANT in "${VARIANTS[@]}"; do
  for SEED in $(seq 0 9); do
    echo "=== ${ENV_NAME} variant=${VARIANT} seed=${SEED} ==="
    python dqn_compare.py \
      --variant "$VARIANT" \
      --seed "$SEED" \
      --env "$ENV_NAME" \
      --max_steps 200000 \
      --log_dir ./logs
  done
done

echo "All LunarLander runs finished."
