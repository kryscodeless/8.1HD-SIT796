#!/bin/bash
#SBATCH --job-name=dqn_cartpole
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

# CartPole-v1: Q1 + Q2 (dqn, ddqn, ddqn_per × seeds 0–9)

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

# Quiet TensorFlow INFO on stderr (avoids filling .err with cpu_feature_guard lines).
export TF_CPP_MIN_LOG_LEVEL=2

if ! python -c "import gymnasium, tensorflow" 2>/dev/null; then
  echo "ERROR: venv is missing deps (got ModuleNotFoundError?). Run: .venv/bin/pip install -r $SCRIPT_DIR/requirements.txt" >&2
  exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

VARIANTS=(dqn ddqn ddqn_per)

for VARIANT in "${VARIANTS[@]}"; do
  for SEED in $(seq 0 9); do
    echo "=== CartPole-v1 variant=${VARIANT} seed=${SEED} ==="
    python dqn_compare.py \
      --variant "$VARIANT" \
      --seed "$SEED" \
      --env CartPole-v1 \
      --max_steps 50000 \
      --log_dir ./logs
  done
done

echo "All CartPole runs finished."
