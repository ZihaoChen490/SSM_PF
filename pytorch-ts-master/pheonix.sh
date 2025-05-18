#!/bin/bash

# Fixed sequence length
SEQ_LEN=96

# Datasets: "path_suffix;freq;name"
#declare -a DATASETS=(
#  "ETT-small/ETTh1.csv;H;ETTh1-small"
#  "ETT-small/ETTh2.csv;H;ETTh2-small"
##  "ETT-small/ETTm1.csv;T;ETTm1-small"
##  "ETT-small/ETTm2.csv;T;ETTm2-small"
#  "exchange_rate/exchange_rate.csv;D;exchange_rate"
#  "traffic/traffic.csv;H;traffic"
##  "weather/weather.csv;T;weather"
##  "electricity/electricity.csv;H;electricity"
#)

#declare -a DATASETS=(
##  "ETT-small/ETTh1.csv;H;ETTh1-small"
##  "ETT-small/ETTh2.csv;H;ETTh2-small"
#  "ETT-small/ETTm1.csv;T;ETTm1-small"
#  "ETT-small/ETTm2.csv;T;ETTm2-small"
##  "exchange_rate/exchange_rate.csv;D;exchange_rate"
##  "traffic/traffic.csv;H;traffic"
#  "weather/weather.csv;T;weather"
#  "electricity/electricity.csv;H;electricity"
#)


declare -a DATASETS=(
  "ETT-small/ETTh1.csv;H;ETTh1-small"
  "ETT-small/ETTh2.csv;H;ETTh2-small"
  "ETT-small/ETTm1.csv;T;ETTm1-small"
  "ETT-small/ETTm2.csv;T;ETTm2-small"
  "exchange_rate/exchange_rate.csv;D;exchange_rate"
  "traffic/traffic.csv;H;traffic"
  "weather/weather.csv;T;weather"
  "electricity/electricity.csv;H;electricity"
)



declare -a PRED_LENS=(336 ) #720 336  192 96
declare -a SEEDS=(42)

PROJECT_ROOT="/storage/home/hcoda1/3/wma79/scratch/pytorch-ts-master"

JOB_SCRIPT="${PROJECT_ROOT}/pytorch-ts-master/pheonix_job.sh"
LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

for ds_info in "${DATASETS[@]}"; do
  IFS=';' read -r DATA_PATH_SUFFIX DATA_FREQ DATA_NAME <<< "$ds_info"
  for PRED_LEN in "${PRED_LENS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      JOB_NAME="dataset-${DATA_NAME}-sl${SEQ_LEN}-pl${PRED_LEN}-s${SEED}"
      echo "Submitting ${JOB_NAME}..."

      sbatch \
        --job-name="${JOB_NAME}" \
        --output="${LOG_DIR}/slurm-${JOB_NAME}-%j.out" \
        --error="${LOG_DIR}/slurm-${JOB_NAME}-%j.err" \
        "${JOB_SCRIPT}" \
        "${DATA_PATH_SUFFIX}" \
        "${DATA_FREQ}" \
        "${PRED_LEN}" \
        "${SEQ_LEN}" \
        "${SEED}" \
        "${DATA_NAME}"

    done
  done

done

echo "All jobs submitted."
