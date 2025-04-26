#!/bin/bash

# 设置基础参数
context_length=96
pred_length=336
device_id=4 # 使用GPU 5
seed=42     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/traffic"
data_path="traffic.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="traffic"  # 数据集名称
diffusion_mode=autoregressive

# 运行训练
echo "Running training with prediction_length=${pred_length}"
OUTDIR=./temp/logs/god_dynamight/traffic_feat1_lags0_pred${pred_length}_context${context_length}_pretrain
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_traffic\
    run_mode=pretrain \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=traffic_feat1_lags0_pred${pred_length}_context${context_length} \
    data.batch_size=32 \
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
    pretrain.epochs=1000 \
    pretrain.load_pretrain_epochs=1000 \
    diffusion.epochs=200 \
    diffusion.load_epochs=1000 \
    diffusion.sampler=DDPM \
    diffusion.sampler_params.num_samples=100 \
    diffusion.mode=${diffusion_mode} \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features}
    > "$OUTDIR/train.log" 2>&1



# 运行预训练
# echo "Running pretraining with prediction_length=${pred_length}"
# OUTDIR=./temp/logs/god_dynamight/traffic_feat1_lags0_pred${pred_length}_context${context_length}_pretrain
# mkdir -p "$OUTDIR"
# CUDA_VISIBLE_DEVICES=${device_id} python run.py \
#     --config-path configs/god_dynamight/exp/pretrain/ \
#     --config-name train_traffic \
#     run_mode=pretrain \
#     device_config.device=cuda:0 \
#     seed=${seed} \
#     data.dataset=${dataset} \
#     wandb.name=traffic_feat1_lags0_pred${pred_length}_context${context_length}_pretrain \
#     data.batch_size=32 \
#     data.context_length=${context_length} \
#     data.prediction_length=${pred_length} \
#     data.num_batches_per_epoch=100 \
#     model.type=exp_dynamight \
#     model.params.hidden_size=64 \
#     model.params.num_layers=3 \
#     model.params.dropout=0.1 \
#     train.max_epochs=1000 \
#     train.learning_rate=1e-3 \
#     train.gradient_clip_val=1.0 \
#     train.use_validation_set=true \
#     data.root_path=${root_path} \
#     data.data_path=${data_path} \
#     data.target=${target} \
#     data.features=${features} \
#     > "$OUTDIR/train.log" 2>&1


# # 运行测试
# echo "Running testing with prediction_length=${pred_length}"
# CUDA_VISIBLE_DEVICES=${device_id} python run.py \
#     --config-name god_dynamight/exp/finetune/train_traffic \
#     +run_mode=test \
#     +device=cuda:0 \
#     +seed=${seed} \
#     +dataset=${dataset} \
#     +wandb.name=traffic_feat1_lags0_pred${pred_length}_context${context_length} \
#     +wandb.project=traffic_experiment \
#     +wandb.entity=your_entity \
#     +data.batch_size=32 \
#     +data.context_length=${context_length} \
#     +data.prediction_length=${pred_length} \
#     +data.num_batches_per_epoch=100 \
#     +model.type=god_dynamight \
#     +model.params.hidden_size=128 \
#     +model.params.num_layers=4 \
#     +model.params.dropout=0.1 \
#     +train.max_epochs=100 \
#     +train.learning_rate=1e-3 \
#     +train.gradient_clip_val=1.0 \
#     +train.use_validation_set=true \
#     +pretrain.epochs=5000 \
#     +pretrain.load_pretrain_epochs=4000 \
#     +diffusion.epochs=100 \
#     +diffusion.load_epochs=0 \
#     +diffusion.sampler=DDPM \
#     +diffusion.sampler_params.num_samples=100 \
#     +diffusion.mode=autoregressive \
#     +data.root_path=${root_path} \
#     +data.data_path=${data_path} \
#     +data.target=${target} \
#     +data.features=${features} 