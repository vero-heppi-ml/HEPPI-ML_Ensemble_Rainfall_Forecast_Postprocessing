#!/bin/bash
#SBATCH --job-name=unet_postprocess
#SBATCH --account=widmannm-ml-emos
#SBATCH --qos=bbdefault
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/postprocess_%j.out
#SBATCH --error=logs/postprocess_%j.err

# ---------------------------------------------------------------------------- #
# Stage 3 of the pipeline: scores, maps and probabilistic verification.
#
#   score_nested_cv.py   per-year and pooled CRPS and CRPSS against the raw
#                        ensemble, CRPSS maps, nested_scores.csv
#   verify_nested_cv.py  pooled ROC curves, reliability diagrams, Brier skill
#                        scores and rank histograms
#
# CPU only; no GPU is needed. Both scripts write inside this repository only
# (each one checks every path before writing) and read the input data
# read-only. Pass a run directory as the first argument; the default is the
# three-seed run.
#
#   sbatch job_postprocess.sh                  # nested_cv_3seed
#   sbatch job_postprocess.sh nested_cv        # the single-seed run
# ---------------------------------------------------------------------------- #

set -e
# Under SLURM, $0 is a copy in the spool directory, so use the submission dir.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/env.sh"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

RUN="${1:-nested_cv_3seed}"
cd "${REPO}/metrics"

echo "=== scores and CRPSS maps for ${RUN}: $(date)"
python3 score_nested_cv.py "${RUN}" --data_dir "${DATA}"

echo "=== pooled probabilistic verification for ${RUN}: $(date)"
python3 verify_nested_cv.py "${RUN}" --data_dir "${DATA}"

echo "=== finished: $(date)"
