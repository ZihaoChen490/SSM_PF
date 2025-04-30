#!/bin/bash

# 设置基础参数
context_length=96
pred_length=192
device_id=5 # 使用GPU 5
seed=42     # 设置随机种子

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
    run_mode=pretrain \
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
    pretrain.epochs=1000 \
    pretrain.load_pretrain_epochs=1000 \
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


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"

#CUDA_VISIBLE_DEVICES=5 python train_model.py  --config-path config/uncond --config-name train_exchange.yaml wandb.name="exchange_ud1_pred336"  pretrain_epochs=300 max_epochs=300 load_pretrain_epochs=300 num_components=4 prediction_length=336
#sampler_params.scale=1.2
#CUDA_VISIBLE_DEVICES=5 python train_cond_model.py --config-path config/cond --config-name wiki2000_nips.yaml  wandb.name="wiki_cd0"  pretrain_epochs=200 max_epochs=400 do_pretrain=true

#for load_epochs in 300 400 500 600 700 800 900 1000; do
#     echo "Running with load_epochs=${load_epochs}"
# for pred_length in 96; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_solar.yaml \
#     wandb.name="solar_ud0_pred${pred_length}" \
#     pretrain_epochs=1000 \
#     max_epochs=20 \
#     load_pretrain_epochs=1000 \
#     num_samples=25 \
#     prediction_length=${pred_length}
# done
#done


#for load_epochs in 100 200 300 400 500 600 700 800 900 1000; do
#      echo "Running with load_epochs=${load_epochs}"
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#    CUDA_VISIBLE_DEVICES=5 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_ud3_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=1000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="autoregressive"
# done
#done
# CUDA_VISIBLE_DEVICES=5 python refinement_experiment.py --config-path config/refinement/ --config-name wiki2000_nips-linear.yaml  wandb.name="wiki_ud8"  ckpt="diffbyol/diffbyol/wiki_ud8/diff_epoch_199.ckpt"


# CUDA_VISIBLE_DEVICES=5 python tstr_experiment.py --config-path config/tstr/ --config-name wiki2000_nips.yaml ckpt="diffbyol/diffbyol/wiki_ud8/diff_epoch_199.ckpt"

# CUDA_VISIBLE_DEVICES=5 # python train_model.py --config-path config/uncond --config-name train_kdd_cup.yaml   wandb.name="kddcup_ud3" pretrain_epochs=400 load_pretrain_epochs=400 max_epochs=420 num_samples=100 #sampler_params.scale=80

# # Run the train_rl_model.py script with the desired command line arguments
# python train_rl_model.py \
#     --config-path config/cond \
#     --config-name electricity_nips.yaml \
#     wandb.name="_rl0" \
#     pretrain_epochs=400 \
#     load_pretrain_epochs=400 \
#     max_epochs=420 \
#     num_samples=100 \
#     # Optionally, uncomment and adjust the next line if you want to use sampler_params.scale
#     # sampler_params.scale=80



# cont_length=96


# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_ETTh2.yaml \
#     wandb.name="ETTh2_feat0_lags0_3_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=5000 \
#     max_epochs=100 \
#     load_pretrain_epochs=5000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=false \
#     use_features=false \
#     context_length=${cont_length} 

# for load_epochs in $(seq 100 100 5000); do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python run.py \
#     --config-path config/uncond \
#     --config-name train_ETTh2.yaml \
#     wandb.name="ETTh2_feat0_lags0_3_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=5000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=false \
#     use_features=false \
#     context_length=${cont_length} 
# done
# done