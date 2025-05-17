#!/bin/bash

# 设置基础参数
context_length=96
pred_length=720
device_id=2 # 使用GPU 5
seed=42     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/weather"
data_path="weather.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="weather"  # 数据集名称
run_mode="pretrain" # 运行模式
encoder_type="dpvae" # 编码器类型
diffusion_mode="autoregressive" # 扩散模式
# 运行训练

for pred_length in 96 192; do
echo "Running training with prediction_length=${pred_length}"

OUTDIR=./temp/logs/exp_dynamight/weather_pred${pred_length}_cont${context_length}_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_weather\
    model.encoder_type=${encoder_type} \
    run_mode=${run_mode} \
    diffusion.mode=${diffusion_mode} \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=weather_pred${pred_length}_cont${context_length}_feat1_lags0_s${seed} \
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
    train.gradient_clip_val=0.5 \
    train.use_validation_set=true \
    model.params.use_features=true \
    pretrain.epochs=1000 \
    pretrain.load_pretrain_epochs=1000 \
    diffusion.epochs=1000 \
    diffusion.load_epochs=1000 \
    diffusion.sampler=DDPM \
    diffusion.sampler_params.num_samples=100 \
    diffusion.mode=traditional \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    train.inverse=false 
    #> "$OUTDIR/${run_mode}_${diffusion_mode}_${pred_length}_s${seed}.log" 2>&1
done