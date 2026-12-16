#!/bin/bash
#SBATCH --job-name=unet_nested_cv
#SBATCH --array=0-5%2
#SBATCH --account=widmannm-ml-emos
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/nested_cv_%A_%a.out
#SBATCH --error=logs/nested_cv_%A_%a.err

# ---------------------------------------------------------------------------- #
# Stage 1 of the pipeline: nested year-wise cross-validation with Optuna.
#
# One array task per outer test year (task i holds out YEARS[i], 0 = 2019 ...
# 5 = 2024); %2 keeps at most two GPUs busy at a time. Each task searches 30
# trials over the learning rate, the batch size and the number of epochs, with
# the encoder depth fixed at 2, then trains the final model of its fold and
# predicts its test year.
#
# Submit from this directory:
#   sbatch job_nested_cv.sh                 # all six folds
#   sbatch --array=5 job_nested_cv.sh       # only the 2024 fold
#
# The search is resumable: a task stopped by the walltime continues from its
# Optuna journal when the same array index is resubmitted.
#
# When all six folds are done:
#   python3 ../unet/nested_cv.py --summary --out_dir ../output/nested_cv
# ---------------------------------------------------------------------------- #

set -e
# Under SLURM, $0 is a copy in the spool directory, so use the submission dir.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/env.sh"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

nvidia-smi
cd "${REPO}/unet"

echo "=== outer fold index ${SLURM_ARRAY_TASK_ID} started at $(date)"

python3 nested_cv.py \
    --outer_index "${SLURM_ARRAY_TASK_ID}" \
    --years 2019,2020,2021,2022,2023,2024 \
    --data_dir "${DATA}" \
    --out_dir "${REPO}/output/nested_cv" \
    --distrib csgd \
    --log_inputs \
    --loc_clim \
    --depths 2 \
    --batch_sizes 8,16,32,64 \
    --epoch_choices 10,15,20,30,40 \
    --lr_min 3e-5 \
    --lr_max 1e-3 \
    --n_trials 30 \
    --sampler_seed 42 \
    --train_seed 42 \
    --tpe_startup_trials 10 \
    --pruner median \
    --pruner_startup_trials 5 \
    --timeout_hours 40 \
    --verbose 2

echo "=== outer fold index ${SLURM_ARRAY_TASK_ID} finished at $(date)"
