#!/bin/bash
#SBATCH --job-name=seegnificant_train
#SBATCH --output=/storage/home/hcoda1/3/wma79/scratch/pytorch-ts-master/slurm_logs/seegnificant-%j.out
#SBATCH --error=/storage/home/hcoda1/3/wma79/scratch/pytorch-ts-master/slurm_logs/seegnificant-%j.err
#SBATCH --account=gts-edyer3-fy20phase1
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=2
#SBATCH --mem-per-gpu=80G
#SBATCH -q inferno
#SBATCH --time=3-00:00:00
#SBATCH --tmp=80G                     # allocate a job‐local tmp directory


# Usage: job.sh <data_path_suffix> <data_freq> <pred_len> <seq_len> <seed> <data_name>
if [ "$#" -ne 6 ]; then
    echo "Usage: $0 <data_path_suffix> <data_freq> <pred_len> <seq_len> <seed> <data_name>"
    exit 1
fi

DATA_PATH_SUFFIX="$1"    # e.g. ETT-small/ETTh1.csv
DATA_FREQ="$2"           # e.g. H or 15min
PRED_LEN="$3"
SEQ_LEN="$4"
SEED_VALUE="$5"
DATA_NAME="$6"          # e.g. ETT-small

# Derive a short name for the .csv
DATASET_NAME=$(basename "${DATA_PATH_SUFFIX}" .csv)
export SLURM_JOB_NAME="tg-${DATA_NAME}-sl${SEQ_LEN}-pl${PRED_LEN}-s${SEED_VALUE}"



# Paths
PROJECT_ROOT="/storage/home/hcoda1/3/wma79/scratch/pytorch-ts-master"
GLUONTS_DIR="${PROJECT_ROOT}/gluon-ts"
TS_DIR="${PROJECT_ROOT}/pytorch-ts-master"
# assume PROJECT_ROOT is already set to .../pytorch-ts-master
TSLIB_DATA="${PROJECT_ROOT}/pytorch-ts-master/tslib_data"


# Move into code directory
cd "${TS_DIR}" || { echo "cd ${TS_DIR} failed"; exit 1; }

# Load Conda
source ~/miniconda3/etc/profile.d/conda.sh
conda deactivate
conda activate tsgrad-env
# --- WandB ---
# ** Ensure wandb package is installed in your ${CONDA_ENV_NAME} environment **
export WANDB_API_KEY="0f8cfef4218a9ee952b62a597af219431f65ab59"
export WANDB_ENTITY="wnr210"
export WANDB_MODE="online"



# Make sure Python sees your local copies
export PYTHONPATH="${GLUONTS_DIR}:${TS_DIR}:${PYTHONPATH}"

# Build Hydra overrides
# Build Hydra overrides
HYDRA_OVERRIDES="\
  data.root_path=${TSLIB_DATA} \
  data.name=${DATA_NAME} \
  data.data_path=${DATA_PATH_SUFFIX} \
  data.freq=${DATA_FREQ} \
  model.pred_len=${PRED_LEN} \
  model.seq_len=${SEQ_LEN} \
  seed=${SEED_VALUE}"

# Launch
srun python -u newtry.py ${HYDRA_OVERRIDES}
