#!/bin/bash

# 固定上下文长度和数据参数
context_length=96
device_id=0  # 对应 CUDA 设备编号
dataset="traffic2"
root_path="./temp/datasets/traffic"
data_path="traffic2.csv"
target="OT"
features="S"
encoder_type="mixture"

# 超参数
batch_size=64
num_batches_per_epoch=100
hidden_size=128
num_layers=4
dropout=0.1
num_components=4
max_epochs=1000
learning_rate=1e-3
gradient_clip_val=1.0

# 循环 sweep 设置
for pred_length in 96; do
  for seed in 11; do
    for diffusion_mode in traditional; do
      echo "Running: pred_len=${pred_length}, seed=${seed}, diffusion=${diffusion_mode}"
      # 输出目录和 wandb name
      OUTDIR=./temp/logs/exp_dynamight/${dataset}_${encoder_type}_pred${pred_length}_cont${context_length}_${diffusion_mode}_s${seed}
      WANDB_NAME=${dataset}_${encoder_type}_pred${pred_length}_cont${context_length}_${diffusion_mode}_s${seed}
      mkdir -p "$OUTDIR"
      # 执行训练命令
      CUDA_VISIBLE_DEVICES=${device_id} python run.py \
        --config-path configs/god_dynamight/exp/pretrain/ \
        --config-name train_ETTh1 \
        run_mode=pretrain \
        device_config.device=cuda:0 \
        device_config.use_multi_gpu=false \
        model.encoder_type=${encoder_type} \
        seed=${seed} \
        data.dataset=${dataset} \
        wandb.name=${WANDB_NAME} \
        data.batch_size=${batch_size} \
        train.use_validation_set=false \
        data.context_length=${context_length} \
        data.prediction_length=${pred_length} \
        data.num_batches_per_epoch=${num_batches_per_epoch} \
        model.type=exp_dynamight \
        model.params.hidden_size=${hidden_size} \
        model.params.num_layers=${num_layers} \
        model.params.dropout=${dropout} \
        model.params.use_features=true \
        model.params.num_components=${num_components} \
        diffusion.epochs=${max_epochs} \
        diffusion.load_epochs=${max_epochs} \
        diffusion.sampler=DDPM \
        diffusion.sampler_params.num_samples=100 \
        model.params.diffusion_mode=traditional \
        train.max_epochs=${max_epochs} \
        pretrain.epochs=${max_epochs} \
        train.learning_rate=${learning_rate} \
        train.gradient_clip_val=${gradient_clip_val} \
        train.inverse=false \
        train.use_validation_set=false \
        data.root_path=${root_path} \
        data.data_path=${data_path} \
        data.target=${target} \
        data.features=${features} 
        #> "$OUTDIR/train.log" 2>&1  # 可选重定向日志
    done
  done
done