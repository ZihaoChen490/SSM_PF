#!/bin/bash

# 设置基础参数
context_length=96
seed=69
root_path="./temp/datasets/exchange_rate"
data_path="exchange_rate.csv"
target="OT"
features="M"
dataset="exchange_rate"

# GPU and prediction length assignment
declare -A GPU_MAP=( [96]=0 [192]=1 [336]=2 )

for pred_length in 96 192 336; do

  device_id=${GPU_MAP[$pred_length]}

  echo "Running pretraining with prediction_length=${pred_length} on GPU ${device_id}"
  OUTDIR=./temp/logs/exp_dynamight/exchange_pred${pred_length}_cont${context_length}_s${seed}_${features}
  mkdir -p "$OUTDIR"

  CUDA_VISIBLE_DEVICES=${device_id} python run.py \
      --config-path configs/god_dynamight/exp/pretrain/ \
      --config-name train_exchange \
      run_mode=pretrain \
      train.precision_mode=mixed16 \
      num_features=5 \
      pretrain.load_pretrain_epochs=1 \
      model.params.use_warmup_padding=false \
      model.encoder_type=dpvae \
      model.params.diffusion_mode=traditional \
      device_config.use_multi_gpu=false \
      device_config.devices="'${device_id}'" \
      seed=${seed} \
      data.dataset=${dataset} \
      wandb.name=exchange_pred${pred_length}_cont${context_length}_s${seed}_${features} \
      data.batch_size=8 \
      data.context_length=${context_length} \
      data.prediction_length=${pred_length} \
      data.num_batches_per_epoch=null \
      model.type=exp_dynamight \
      model.params.hidden_size=128 \
      model.params.num_layers=4 \
      model.params.dropout=0.1 \
      model.params.use_features=true \
      model.params.num_components=7 \
      train.max_epochs=2000 \
      train.use_amp=true \
      pretrain.epochs=2000 \
      diffusion.epochs=10 \
      finetune.epochs=10 \
      train.learning_rate=1e-3 \
      train.gradient_clip_val=1.0 \
      train.inverse=false \
      train.use_validation_set=true \
      data.root_path=${root_path} \
      data.data_path=${data_path} \
      data.target=${target} \
      data.features=${features} \
      > "$OUTDIR/train_${pred_length}.log" 2>&1 &
done

wait
echo "All jobs submitted and running in parallel."
