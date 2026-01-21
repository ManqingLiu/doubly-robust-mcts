#!/bin/bash
#SBATCH --job-name=dr-mcts
#SBATCH --output=results/logs/output_%A_%a.txt
#SBATCH --error=results/logs/error_%A_%a.txt
#SBATCH -c 10
#SBATCH -t 50:00:00
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=10G

# ============================================================
# DR-MCTS Experiment Runner
# ============================================================
# Usage:
#   sbatch scripts/run_experiments.sh
#
# Before running:
#   1. Update PYTHONPATH to your project directory
#   2. Update module load commands for your cluster
#   3. Create/activate your virtual environment
# ============================================================

# Add project root to PYTHONPATH (update this path)
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Load cluster modules (customize for your cluster)
# module load gcc/14.2.0
# module load python/3.13.1

# Activate virtual environment
# source venv/bin/activate

# Create results directory if needed
mkdir -p results/logs

# Run experiments
python src/Go_comparison.py \
  --algorithms MCTS MCTS-DR-betaStar MCTS-IS MENTS BTS DENTS MaxMCTS-lambda05 \
  --rollouts 100 \
  --games 50 \
  --game-type go \
  --no-plots
