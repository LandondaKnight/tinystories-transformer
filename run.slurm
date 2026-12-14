#!/bin/bash
# Submit from the repository root in an environment with PyTorch 2.10+.
#SBATCH --job-name=tinystories
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
# Activate the appropriate Python environment before sbatch, or load your
# site's PyTorch module here. QB4 final run used pytorch/2.10.0.
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 model.py
python3 train.py --out "runs/$SLURM_JOB_ID" --data data "$@"
python3 measure.py "runs/$SLURM_JOB_ID/checkpoint.pt"
