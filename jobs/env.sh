# ---------------------------------------------------------------------------- #
# Environment shared by every job script. Edit the three paths for your system.
#
# The values below are those of the BlueBEAR HPC (University of Birmingham) run
# that produced the results in output/. The module lines load Python 3.9 with
# CUDA 11.3; replace them with whatever makes TensorFlow 2.8 work on your
# machine, or activate a Conda environment built from requirements.txt instead.
# ---------------------------------------------------------------------------- #

# Repository root (the directory that holds this jobs/ folder).
REPO="${REPO:-/rds/projects/w/widmannm-ml-emos/Veronica/UNET_NCMRWF_18_25_CV_v3_Git}"

# Input data, read only: X_trainval.npy, Y_trainval.npy, trainval_dow.npy,
# X_constant.npy and, for the verification scripts, X_raw_trainval.npy.
# This variant of the repository has no real data, so the default is the
# synthetic set; point DATA at the real arrays if you have them.
DATA="${DATA:-${REPO}/data/synthetic}"

# Python virtual environment with the packages of requirements.txt.
VENV="${VENV:-/rds/projects/w/widmannm-ml-emos/naosevuo/envs/tf_env39}"

module purge
module load bluebear
module load bear-apps/2021a/live
module load Python/3.9.5-GCCcore-10.3.0
module load CUDA/11.3.1
module load cuDNN/8.2.1.32-CUDA-11.3.1

source "${VENV}/bin/activate"
export TF_CPP_MIN_LOG_LEVEL=2
export UNET_DATA_DIR="${DATA}"
