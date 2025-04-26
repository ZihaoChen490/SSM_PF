#!/usr/bin/env bash
set -e

# usage(){
#   cat <<EOF
# Usage: $0 [options]
#   -g  GPU index (default: 0)
#   -d  Dataset key (default: elec)
#   -n  Run name (default: default_run)
#   --eval     only evaluation (will load from --path)
#   --path     checkpoint path when eval mode
#   --help     this message
# EOF
#   exit 1
# }

# defaults
GPU=7
DATASET="electricity_nips"
DATA="elec"
NAME="ddpm_d"
MODE="--train"
PATH_ARG=""

while [[ $# -gt 0 ]]; do
  case $1 in
    -g|--gpu)        GPU="$2";       shift 2;;
    -d|--dataset)    DATASET="$2";   shift 2;;
    -n|--name)       NAME="$2";      shift 2;;
    --eval)          MODE="--eval";  shift;;
    --path)          PATH_ARG="--path $2"; shift 2;;
    --data)          DATA="$2";   shift 2;;   
    -h|--help)       usage;;
    *) echo "Unknown arg: $1"; usage;;
  esac
done

export CUDA_VISIBLE_DEVICES=$GPU

python exp/ScoreGradPred/run_elec.py \
  -g $GPU \
  -d $DATASET \
  --data $DATA \
  --name $NAME \
  $MODE $PATH_ARG
