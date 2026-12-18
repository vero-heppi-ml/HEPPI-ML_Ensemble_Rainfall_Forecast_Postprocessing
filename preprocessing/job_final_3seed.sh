#!/bin/bash
#SBATCH --job-name=unet_final_3seed
#SBATCH --array=0-5%2
#SBATCH --account=widmannm-ml-emos
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/final_3seed_%A_%a.out
#SBATCH --error=logs/final_3seed_%A_%a.err

# ---------------------------------------------------------------------------- #
# Stage 2 of the pipeline: final models with three seeds.
#
# No new hyperparameter search. For each outer test year the hyperparameters
# already selected by stage 1 (output/nested_cv/outer_<T>/best_hyperparameters.json)
# are retrained with seeds 42, 43 and 44, and the predicted CSGD parameters are
# averaged over the seeds. Results go to output/nested_cv_3seed/, so the
# single-seed run of stage 1 is left untouched.
#
#   sbatch job_final_3seed.sh
# ---------------------------------------------------------------------------- #

set -e
# Under SLURM, $0 is a copy in the spool directory, so use the submission dir.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/env.sh"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

nvidia-smi
cd "${REPO}/unet"

echo "=== outer fold index ${SLURM_ARRAY_TASK_ID} started at $(date)"

python3 final_multiseed.py \
    --outer_index "${SLURM_ARRAY_TASK_ID}" \
    --years 2019,2020,2021,2022,2023,2024 \
    --data_dir "${DATA}" \
    --out_dir "${REPO}/output" \
    --src_run nested_cv \
    --dst_run nested_cv_3seed \
    --seeds 42,43,44 \
    --distrib csgd \
    --log_inputs \
    --loc_clim \
    --verbose 2

echo "=== outer fold index ${SLURM_ARRAY_TASK_ID} finished at $(date)"
