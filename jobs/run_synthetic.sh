#!/bin/bash
# ---------------------------------------------------------------------------- #
# End-to-end run of the whole pipeline on the synthetic data in data/synthetic/.
#
# This is a smoke test, not a reproduction. The data are simulated - nothing in
# them comes from NCMRWF, IMD or any other real source - and the grid is 32 x 32
# with about 40 days per year, so the scores it prints say nothing about the
# method. See data/synthetic/README.md.
#
# The data are generated from a seed if they are not already there, so the whole
# thing runs from a fresh clone with no inputs of any kind.
#
# Needs no GPU and no SLURM, only the packages of requirements.txt on the PATH.
# About five minutes per outer fold on a single CPU core, so under an hour for
# all three stages and all six folds; faster on a multi-core machine.
#
#     cd jobs && ./run_synthetic.sh
#
# On a shared HPC system this is still minutes of CPU work: run it on a compute
# node, not on a login node, e.g.
#
#     srun --account=<account> --qos=<qos> --cpus-per-task=4 --mem=16G \
#          --time=01:00:00 --pty ./run_synthetic.sh
#
# Settings may be overridden from the environment, e.g. a quicker or slower run:
#
#     N_TRIALS=1 EPOCH_CHOICES=1 SEEDS=42 ./run_synthetic.sh
#     N_TRIALS=10 EPOCH_CHOICES=5,10 ./run_synthetic.sh
#
# YEARS needs at least three years. One is held out as the outer test fold and
# the inner loop leaves one of the rest out in turn, so two years would leave
# the inner training set empty and nested_cv.py stops on an assertion.
# ---------------------------------------------------------------------------- #
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

export UNET_DATA_DIR="${UNET_DATA_DIR:-${REPO}/data/synthetic}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"     # CPU by default

# A deliberately tiny search: enough trials and epochs to exercise the code
# paths, far too few to tune anything.
YEARS="${YEARS:-2019,2020,2021,2022,2023,2024}"
N_TRIALS="${N_TRIALS:-3}"
EPOCH_CHOICES="${EPOCH_CHOICES:-2,3}"
BATCH_SIZES="${BATCH_SIZES:-8}"
SEEDS="${SEEDS:-42,43}"
# Narrower than the 3e-5 to 1e-3 of the real runs. Two or three epochs is too
# short a budget for the top of that range: a fold that draws a learning rate
# near 1e-3 ends up worse than the raw ensemble, which makes the smoke test look
# like a failure when it is only a mismatched search space.
LR_MIN="${LR_MIN:-3e-5}"
LR_MAX="${LR_MAX:-5e-4}"
SRC_RUN="${SRC_RUN:-synthetic_nested_cv}"
DST_RUN="${DST_RUN:-synthetic_nested_cv_3seed}"

OUT="${REPO}/output"

n_years=$(awk -F, '{print NF}' <<< "${YEARS}")
echo "repository  ${REPO}"
echo "data        ${UNET_DATA_DIR}"
echo "outputs     ${OUT}/${SRC_RUN}, ${OUT}/${DST_RUN}"
echo "folds       ${n_years} (${YEARS})"
echo

# --- stage 0: generate the data if they are not there ----------------------- #
if [[ ! -f "${UNET_DATA_DIR}/Y_trainval.npy" ]]; then
    echo "=== stage 0: generating the synthetic data ================"
    "${PYTHON}" "${REPO}/preprocessing/make_synthetic_data.py" --dest "${UNET_DATA_DIR}"
    echo
fi

# --- stage 1: nested CV, one outer fold at a time --------------------------- #
cd "${REPO}/unet"
for ((i = 0; i < n_years; i++)); do
    echo "=== stage 1: outer fold ${i} ==============================="
    "${PYTHON}" nested_cv.py \
        --outer_index "${i}" \
        --years "${YEARS}" \
        --log_inputs --loc_clim \
        --depths 2 --batch_sizes "${BATCH_SIZES}" --epoch_choices "${EPOCH_CHOICES}" \
        --lr_min "${LR_MIN}" --lr_max "${LR_MAX}" \
        --n_trials "${N_TRIALS}" --tpe_startup_trials "${N_TRIALS}" --pruner none \
        --out_dir "${OUT}/${SRC_RUN}" \
        --verbose 0
done

"${PYTHON}" nested_cv.py --summary --years "${YEARS}" --out_dir "${OUT}/${SRC_RUN}"

# --- stage 2: final models for several seeds, parameters averaged ------------ #
for ((i = 0; i < n_years; i++)); do
    echo "=== stage 2: outer fold ${i} ==============================="
    "${PYTHON}" final_multiseed.py \
        --outer_index "${i}" \
        --years "${YEARS}" \
        --seeds "${SEEDS}" \
        --log_inputs --loc_clim \
        --out_dir "${OUT}" --src_run "${SRC_RUN}" --dst_run "${DST_RUN}" \
        --verbose 0
done

# --- stage 3: scores, maps and probabilistic verification ------------------- #
cd "${REPO}/metrics"
echo "=== stage 3a: CRPS, CRPSS and maps ========================"
"${PYTHON}" score_nested_cv.py "${DST_RUN}" --years "${YEARS}"

echo "=== stage 3b: ROC, reliability, rank histograms ============"
"${PYTHON}" verify_nested_cv.py "${DST_RUN}" --years "${YEARS}"

echo
echo "Done. Synthetic results:"
echo "  ${OUT}/${SRC_RUN}/nested_cv_summary.csv"
echo "  ${OUT}/${DST_RUN}/scoring/nested_scores.csv"
echo "  ${OUT}/plots/pooled_${YEARS%%,*}_${YEARS##*,}_${DST_RUN}/"
echo "  ${OUT}/plots/CRPSS_raw/CRPSS_*_${DST_RUN}_vs_raw.png"
echo
echo "The data are simulated and the search is tiny: these numbers are a smoke"
echo "test, not a result. See data/synthetic/README.md."
