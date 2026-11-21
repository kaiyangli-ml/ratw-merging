#!/usr/bin/env bash
#SBATCH --job-name=rw_l14
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# Choose your own partition, GPU model and memory according to the actual L/14 workload.
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
RW_BUNDLE=${RW_BUNDLE:?Set RW_BUNDLE to the extracted bundle directory}
RW_CONFIG=${RW_CONFIG:?Set RW_CONFIG to your configuration file}
RW_PYTHON=${RW_PYTHON:-python}
cd "$RW_BUNDLE"
exec "$RW_PYTHON" run.py "$@" --config "$RW_CONFIG"
