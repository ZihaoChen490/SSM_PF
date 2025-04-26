#!/usr/bin/env bash
set -e
export PYTHONPATH="$PWD"


ROOT=./temp/datasets/electricity
CSV=electricity.csv
IN_DIM=1 #321
PCT=0.2
STEPS=1000
BETA_END=0.1

# fixed context length:
CTX=96

# list of prediction lengths you want to try:
PREDS=(96)

export HYDRA_FULL_ERROR=1
export CUDA_LAUNCH_BLOCKING=1

# Map task → config file (relative to repo root)
for PRED in "${PREDS[@]}"; do
  OUTDIR=./temp/logs/d3vae/d3vae_electricity_ctx${CTX}_pred${PRED}
  mkdir -p "$OUTDIR"
  echo "▶︎ D³VAE on ELC: ctx=${CTX}, pred=${PRED} → $OUTDIR"
  CUDA_VISIBLE_DEVICES=7 python ./exp/D3VAE/main.py \
    --root_path "$ROOT" \
    --data_path "$CSV" \
    --sequence_length "$CTX" \
    --prediction_length "$PRED" \
    --input_dim "$IN_DIM" \
    --percentage "$PCT" \
    --diff_steps "$STEPS" \
    --beta_end "$BETA_END" \
    --features S
    #> "$OUTDIR/train.log" 2>&1
done
