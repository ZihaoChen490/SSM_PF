#!/bin/bash

# 设置基础参数
context_length=96
pred_length=720
device_id=6 # 使用GPU 5
seed=42     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/ETT-small"
data_path="ETTh1.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="ETTh1"  # 数据集名称


# 运行训练
echo "Running training with prediction_length=${pred_length}"
OUTDIR=./temp/logs/god_dynamight/ETTh1_feat1_lags0_pred${pred_length}_context${context_length}_pretrain
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_ETTh1\
    run_mode=pretrain \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=ETTh1_feat1_lags0_pred${pred_length}_context${context_length} \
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
    train.gradient_clip_val=1.0 \
    train.use_validation_set=true \
    pretrain.epochs=1000 \
    pretrain.load_pretrain_epochs=1000 \
    diffusion.epochs=200 \
    diffusion.load_epochs=0 \
    diffusion.sampler=DDPM \
    diffusion.sampler_params.num_samples=100 \
    diffusion.mode=autoregressive \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features}
     > "$OUTDIR/train.log" 2>&1

#!/bin/bash

# for load_epochs in 400 500 600 700 800 900 1000 1100; do
#       echo "Running with load_epochs=${load_epochs}"
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python run.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="train_traffic_ud5_pred${pred_length}" \
#     pretrain_epochs=400 \
#     max_epochs=${load_epochs} \
#     load_pretrain_epochs=400 \
#     num_samples=25 \
#     prediction_length=${pred_length} \
#     sampler="auto_ddpm"
# done
#done
#CUDA_VISIBLE_DEVICES=6 python train_cond_model.py --config-path config/cond --config-name traffic_nips.yaml  wandb.name="traffic_cd0"  pretrain_epochs=400 max_epochs=400 num_samples=20  #sampler_params.scale=80

#CUDA_VISIBLE_DEVICES=6 python refinement_experiment.py --config-path config/refinement/ --config-name traffic_nips-linear.yaml  wandb.name="traffic_ud6"  ckpt="diffbyol/diffbyol/traffic_ud6/diff_epoch_199.ckpt"


# CUDA_VISIBLE_DEVICES=6 python tstr_experiment.py --config-path config/tstr/ --config-name traffic_nips.yaml ckpt="diffbyol/diffbyol/traffic_ud6/diff_epoch_199.ckpt"

# for load_epochs in 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#        echo "Running with load_epochs=${load_epochs}"
# cont_length=96

# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python train_model.py \
#     --config-path configs/uncond \
#     --config-name train_ETTh2.yaml \
#     wandb.name="ETTh2_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=4000 \
#     max_epochs=2000 \
#     load_pretrain_epochs=3000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="traditional" \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length}

# for load_epochs in $(seq 100 100 3000); do
#     echo "Running with prediction_length=${pred_length}"
#         CUDA_VISIBLE_DEVICES=7 python run.py \
#         --config-path config/uncond \
#         --config-name train_ETTh2.yaml \
#         wandb.name="ETTh2_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#         pretrain_epochs=3000 \
#         max_epochs=1000 \
#         load_pretrain_epochs=${load_epochs} \
#         num_samples=100 \
#         prediction_length=${pred_length} \
#         diffusion_mode=autoregressive \
#         use_lags=False \
#         use_features=False \
#         context_length=${cont_length} 
#     done
#done

# for pred_length in 336; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=600 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=traditional \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} 
  

# # for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
# #   echo "Running with prediction_length=${pred_length}"
# #     CUDA_VISIBLE_DEVICES=6 python run.py \
# #     --config-path config/uncond \
# #     --config-name train_weather.yaml \
# #     wandb.name="weather_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
# #     pretrain_epochs=4000 \
# #     max_epochs=100 \
# #     load_pretrain_epochs=${load_epochs} \
# #     num_samples=100 \
# #     prediction_length=${pred_length} \
# #     diffusion_mode=traditional \
# #     use_lags=False \
# #     use_features=False \
# #     context_length=${cont_length} 
# # done
# done


# for load_epochs in 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#         echo "Running with load_epochs=${load_epochs}"
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_ETTh1.yaml \
#     wandb.name="ETTh1_ud1_pred${pred_length}" \
#     pretrain_epochs=800 \
#     max_epochs=1000 \
#     load_pretrain_epochs=800 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=True \
#     use_features=True \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     sampler_params.scale=1
# done
#done






