#!/usr/bin/env bash
#
# run_timegrad.sh
#
# Usage:
#   ./run_timegrad.sh <dataset> <config_name> <gpu_id> <num_workers>
#
# Examples:
#   ./run_timegrad.sh elec   ddpm_d  0 8
#   ./run_timegrad.sh traffic ddpm_c  1 4

DATASET=${1:-traffic}       # elec | traffic
CFGNAME=${2:-ddpm_d}     # ddpm_d | ddpm_c
GPU=${3:-0}              # CUDA device
WORKERS=${4:-4}          # DataLoader num_workers

CUDA_VISIBLE_DEVICES=7 python exp/Timegrad/run_timegrad.py \
  --dataset   "${DATASET}" \
  --name    "${CFGNAME}" \
  --gpu        "${GPU}" \
  --workers   "${WORKERS}" \

