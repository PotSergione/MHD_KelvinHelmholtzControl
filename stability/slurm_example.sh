#!/bin/bash
#SBATCH --job-name=kh-stability
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
export OMP_NUM_THREADS=1

kh-stability-inductive \
  --re 1000 \
  --rem 100 \
  --alfven-squared 3 \
  --shear-position 0.5 \
  --current-position 0.5 \
  --resolution 256 \
  --count 100 \
  --output runs/stability
