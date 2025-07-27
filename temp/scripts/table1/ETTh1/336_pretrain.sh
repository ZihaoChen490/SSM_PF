#!/bin/bash

# 固定上下文长度和数据list参数
context_length=336
device_id=5  # 对应 CUDA 设备编号
dataset="ETTh1"
root_path="./temp/datasets/ETT-small"
data_path="ETTh1.csv"
target="OT"
features="M"
encoder_type="dpvae"

# 超参数
batch_size=1
num_batches_per_epoch=null
hidden_size=128
num_layers=4
dropout=0.1
num_components=7
max_epochs=200
learning_rate=1e-3
gradient_clip_val=0.01
# 循环 sweep 设置
for run_mode in "diffusion" "test_diffusion"; do
for pred_length in 336; do
  for seed in 12; do
    for diffusion_mode in autoregressive; do
      # 输出目录和 wandb name
      OUTDIR=./temp/logs/exp_dynamight/${dataset}_pred${pred_length}_cont${context_length}_s${seed}_${features}
      WANDB_NAME=${dataset}_pred${pred_length}_cont${context_length}_s${seed}_${features}
      mkdir -p "$OUTDIR"
      echo "Running: pred_len=${pred_length}, seed=${seed}, diffusion=${diffusion_mode}"
      echo "OUTDIR=${OUTDIR},run_mode=${run_mode}"
      # 执行训练命令
      CUDA_VISIBLE_DEVICES=${device_id} python run.py \
        --config-path configs/exp/pretrain/ \
        --config-name train_ETTh1 \
        run_mode=${run_mode} \
        pretrain.load_pretrain_epochs=null \
        train.check_val_every_n_epoch=1 \
        train.eval_every=1 \
        device_config.device=cuda:0 \
        num_features=5 \
        num_channels=1 \
        device_config.use_multi_gpu=false \
        model.params.use_warmup_padding=false \
        model.params.enc_in=1 \
        model.params.c_out=1 \
        train.precision_mode=float64 \
        train.use_amp=false \
        device_config.gpu_type=cuda \
        device_config.use_gpu=true \
        device_config.devices=\'0\' \
        model.encoder_type=${encoder_type} \
        seed=${seed} \
        data.dataset=${dataset} \
        wandb.name=${WANDB_NAME} \
        data.batch_size=${batch_size} \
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
        diffusion.joint_finetune_mode=true \
        model.params.diffusion_mode=${diffusion_mode} \
        train.max_epochs=${max_epochs} \
        pretrain.epochs=${max_epochs} \
        train.learning_rate=${learning_rate} \
        train.gradient_clip_val=${gradient_clip_val} \
        train.inverse=false \
        train.use_validation_set=true \
        data.root_path=${root_path} \
        data.data_path=${data_path} \
        data.target=${target} \
        data.features=${features} \
        > "$OUTDIR/${run_mode}_${diffusion_mode}_${pred_length}.log" 2>&1
    done
  done
done
done
        #device_config.devices=\'2,2\' \
