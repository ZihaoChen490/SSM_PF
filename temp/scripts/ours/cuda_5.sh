#!/bin/bash

# 设置基础参数
context_length=96
pred_length=192
device_id=5 # 使用GPU 5
seed=31     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/electricity"
data_path="electricity.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="electricity"  # 数据集名称


# 运行训练
echo "Running training with prediction_length=${pred_length}"

OUTDIR=./temp/logs/exp_dynamight/electricity_dpvae_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_electricity\
    run_mode=test_pretrain \
    model.encoder_type=dpvae \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=electricity_dpvae_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed} \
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
    train.gradient_clip_val=0.8 \
    train.use_validation_set=true \
    pretrain.epochs=1200 \
    pretrain.load_pretrain_epochs=1200 \
    diffusion.epochs=200 \
    diffusion.load_epochs=1000 \
    diffusion.sampler=DDPM \
    diffusion.sampler_params.num_samples=100 \
    diffusion.mode=traditional \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    train.inverse=false \
    model.params.num_components=4 \
    model.params.use_features=true 
    #> "$OUTDIR/pretrain_${pred_length}.log" 2>&1
