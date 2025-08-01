#!/bin/bash

# 固定上下文长度和数据list参数
context_length=96
device_id=4,5  # 对应 CUDA 设备编号
dataset="ETTh1"
features="M"
encoder_type="dpvae"

# 超参数
batch_size=32
num_batches_per_epoch=null
dropout=0.1
num_components=7
max_epochs=200
learning_rate=1e-3
gradient_clip_val=1.0
# 循环 sweep 设置
for pred_length in 96 192; do
for run_mode in "pretrain" "test_pretrain"; do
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
        pretrain.load_pretrain_epochs=1 \
        train.check_val_every_n_epoch=1 \
        train.eval_every=1 \
        device_config.device=cuda:0 \
        num_channels=1 \
        device_config.use_multi_gpu=true \
        model.params.enc_in=1 \
        model.params.c_out=1 \
        train.precision_mode=mixed16 \
        train.use_amp=true \
        device_config.devices=\'4,5\' \
        model.encoder_type=${encoder_type} \
        seed=${seed} \
        data.dataset=${dataset} \
        wandb.name=${WANDB_NAME} \
        data.batch_size=${batch_size} \
        data.context_length=${context_length} \
        data.prediction_length=${pred_length} \
        data.num_batches_per_epoch=${num_batches_per_epoch} \
        model.type=exp_dynamight \
        model.params.dropout=${dropout} \
        model.params.num_components=${num_components} \
        diffusion.epochs=${max_epochs} \
        diffusion.load_epochs=${max_epochs} \
        model.params.diffusion_mode=${diffusion_mode} \
        train.max_epochs=${max_epochs} \
        pretrain.epochs=${max_epochs} \
        train.learning_rate=${learning_rate} \
        train.gradient_clip_val=${gradient_clip_val} \
        data.features=${features} \
        > "$OUTDIR/${run_mode}_${diffusion_mode}_${pred_length}.log" 2>&1
    done
  done
done
done
        #device_config.devices=\'2,2\' \
