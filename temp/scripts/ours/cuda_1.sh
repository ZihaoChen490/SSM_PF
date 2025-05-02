#!/bin/bash

# 设置基础参数
context_length=96
pred_length=96
device_id=1 # 使用GPU 5
seed=123     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/traffic"
data_path="traffic.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="traffic"  # 数据集名称
<<<<<<< HEAD
encoder_type="mixture" # 编码器类型
run_mode="pretrain" # 运行模式
diffusion_mode="no_latent" # 扩散模式
for pred_length in 96 192; do
=======


for pred_length in 96; do
>>>>>>> 418f29e54712b2d36f700aa1165d3a199b356327
echo "Running training with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/traffic_${encoder_type}_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_traffic\
    model.encoder_type=mixture \
    run_mode=${run_mode} \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=traffic_${encoder_type}_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    train.max_epochs=1000 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.use_validation_set=true \
    model.params.use_features=true \
    pretrain.epochs=1000 \
    pretrain.load_pretrain_epochs=1000 \
    diffusion.epochs=200 \
    diffusion.load_epochs=500 \
    diffusion.sampler=DDPM \
    diffusion.sampler_params.num_samples=100 \
    diffusion.mode=diffusion_mode \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
<<<<<<< HEAD
    train.inverse=false \
    > "$OUTDIR/${run_mode}_${encoder_type}_${pred_length}_${diffusion_mode}.log" 2>&1
=======
    train.inverse=false
    > "$OUTDIR/train.log" 2>&1
>>>>>>> 418f29e54712b2d36f700aa1165d3a199b356327
done