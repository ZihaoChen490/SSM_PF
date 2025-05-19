#!/usr/bin/env bash
set -e
source venv/bin/activate

GPU_USED=5,6,7
DEVICES=0,1,2

export CUDA_VISIBLE_DEVICES=$GPU_USED
ROOT=/nethome/aandre8/great_explosion_murder_god_dynamight/temp/datasets/


IN_DIM=1

PCT=1
STEPS=1000
BETA_END=0.1
BATCH_SIZE=8
NUM_WORKERS=0

PATIENCE=3 

REPEAT=1 

# fixed context length:
CTX=336

# list of prediction lengths you want to try:
PREDS=(336)

# Map task → config file (relative to repo root)
# DATASETS=("electricity" "ETTh1" "ETTh2" "ETTm1" "ETTm2" "traffic" "weather" "exchange_rate")
DATASETS=("traffic" "weather" "exchange_rate")

for DATASET in "${DATASETS[@]}"; do
  for PRED in "${PREDS[@]}"; do
    OUTDIR=./temp/logs/d3vae/${DATASET}/ctx${CTX}_pred${PRED}
    mkdir -p "$OUTDIR"
    rm -f "${OUTDIR}/train.log"

    echo "▶︎ D³VAE on ELC: ctx=${CTX}, pred=${PRED} → $OUTDIR"
    python ./exp/D3VAE/main.py \
      --root_path "${ROOT}/${DATASET}/" \
      --data_path "${DATASET}.csv" \
      --batch_size "$BATCH_SIZE" \
      --num_workers "$NUM_WORKERS" \
      --sequence_length "$CTX" \
      --prediction_length "$PRED" \
      --input_dim "$IN_DIM" \
      --percentage "$PCT" \
      --diff_steps "$STEPS" \
      --itr "$REPEAT" \
      --beta_end "$BETA_END" \
      --checkpoints "$OUTDIR" \
      --log_dir "${OUTDIR}/train.log" \
      --use_multi_gpu \
      --devices $DEVICES \
      --features S \
      --patience "$PATIENCE"
  done
done