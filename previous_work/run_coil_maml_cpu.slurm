#!/bin/bash
#SBATCH --job-name=coil_maml_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=hpg-dev          # or hpg-dev for <=12h tests
#SBATCH --account=eel5840
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --chdir=/blue/eel5840/akatikhaneni/research/coils

# Use your ml-base env directly (no module load needed)
PYTHON=/blue/eel5840/akatikhaneni/envs/ml-base/bin/python

# Respect 2-CPU limit for BLAS / TF
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=2
export TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
export MPLBACKEND=Agg

mkdir -p logs figs

# Run your script
"$PYTHON" SIHAN_Coil_leg.py
