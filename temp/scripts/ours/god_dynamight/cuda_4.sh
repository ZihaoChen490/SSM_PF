# # 设置基础参数
# context_length=96
# pred_length=192
# device_id=3 # 使用GPU 5
# seed=24     # 设置随机种子

# # 设置数据集参数
# root_path="./temp/datasets/ETT-small"
# data_path="ETTh1.csv"
# target="OT"  # 目标变量
# features="S"  # 多变量模式
# dataset="ETTh1"  # 数据集名称

# # 运行预训练
# echo "Running pretraining with prediction_length=${pred_length}"
# OUTDIR=./temp/logs/god_dynamight/ETTh1_feat0_lags0_pred${pred_length}_context${context_length}_pretrain
# mkdir -p "$OUTDIR"
# CUDA_VISIBLE_DEVICES=${device_id} python run.py \
#     --config-path configs/god_dynamight/exp/pretrain/ \
#     --config-name train_ETTh1 \
#     run_mode=pretrain \
#     device_config.device=cuda:0 \
#     seed=${seed} \
#     data.dataset=${dataset} \
#     wandb.name=ETTh1_feat0_lags0_pred${pred_length}_context${context_length}_pretrain \
#     data.batch_size=32 \
#     data.context_length=${context_length} \
#     data.prediction_length=${pred_length} \
#     data.num_batches_per_epoch=100 \
#     model.type=exp_dynamight \
#     model.params.hidden_size=128 \
#     model.params.num_layers=4 \
#     model.params.dropout=0.1 \
#     train.max_epochs=1000 \
#     pretrain_epochs=1000 \
#     train.learning_rate=1e-3 \
#     train.gradient_clip_val=1.0 \
#     train.use_validation_set=true \
#     data.root_path=${root_path} \
#     data.data_path=${data_path} \
#     data.target=${target} \
#     data.features=${features} \
#     > "$OUTDIR/train.log" 2>&1

# 设置基础参数
context_length=96
pred_length=192
device_id=4 # 使用GPU 5
seed=42     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/ETT-small"
data_path="ETTh1.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="ETTh1"  # 数据集名称
diffusion_mode=autoregressive

# 运行训练
echo "Running training with prediction_length=${pred_length}"
OUTDIR=./temp/logs/god_dynamight/ETTh1_feat1_lags0_pred${pred_length}_context${context_length}_pretrain
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/diffusion/ \
    --config-name train_ETTh1\
    run_mode=diffusion \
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
    pretrain.epochs=5000 \
    pretrain.load_pretrain_epochs=4000 \
    diffusion.epochs=1000 \
    diffusion.load_epochs=1000 \
    diffusion.sampler=DDPM \
    diffusion.sampler_params.num_samples=100 \
    diffusion.mode=${diffusion_mode} \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features}
     > "$OUTDIR/diffusion_${diffusion_mode}_train.log" 2>&1



# for pred_length in 96 192 336 720; do
#   echo "Running with prediction_length=${pred_length}"
#   CUDA_VISIBLE_DEVICES=4 python run.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_ud0_pred${pred_length}" \
#     pretrain_epochs=400 \
#     max_epochs=400 \
#     load_pretrain_epochs=400 \
#     num_samples=20 \
#     prediction_length=${pred_length}
# done

# for load_epochs in 1000; do
#     echo "Running with load_epochs=${load_epochs}"
#     for pred_length in 336; do
#     echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=4 python train_model.py \
#         --config-path config/uncond \
#         --config-name train_weather.yaml \
#         wandb.name="weather_ud1_pred${pred_length}" \
#         pretrain_epochs=1000 \
#         max_epochs=1000 \
#         load_pretrain_epochs=${load_epochs} \
#         num_samples=20 \
#         prediction_length=${pred_length}
#     done
# done


#for load_epochs in 300 400 500 600 700 800 900 1000; do
#     echo "Running with load_epochs=${load_epochs}"
# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#   CUDA_VISIBLE_DEVICES=4 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_ud3_pred${pred_length}" \
#     pretrain_epochs=1000 \
#     max_epochs=10 \
#     load_pretrain_epochs=1000 \
#     num_samples=20 \
#     prediction_length=${pred_length}
# done
#done


# for load_epochs in 100 200 300 400 500 600 700 800 900 1000; do
#  echo "Running with load_epochs=${load_epochs}"
# for pred_length in 96; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=4 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_ETTh1.yaml \
#     wandb.name="ETTh1_ud2_pred${pred_length}" \
#     pretrain_epochs=500 \
#     max_epochs=1000 \
#     load_pretrain_epochs=500 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=True \
#     use_features=False \
#     consistency_mode=False
# done
#done


# for load_epochs in 1000; do
#     echo "Running with load_epochs=${load_epochs}"
#     for pred_length in 720; do
#     echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=4 python train_model.py \
#         --config-path config/uncond \
#         --config-name train_ETTh1.yaml \
#         wandb.name="ETTh1_ud1_pred${pred_length}" \
#         pretrain_epochs=1000 \
#         max_epochs=1000 \
#         load_pretrain_epochs=${load_epochs} \
#         num_samples=100 \
#         prediction_length=${pred_length} \
#         sampler_params.scale=1 \
#         diffusion_mode=autoregressive
#     done
# done


# cont_length=96


# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=0,1 python run.py \
#     --config-path configs/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     loader=auto_ts_lib \
#     root_path=./temp/datasets/weather \
#     data_path=weather.csv \
#     pretrain_epochs=1000 \
#     dataset=custom \
#     max_epochs=500 \
#     load_pretrain_epochs=1000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_lags=false \
#     use_features=false \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     sampler_params.scale=1

    
# for load_epochs in $(seq 100 100 4000); do
#     CUDA_VISIBLE_DEVICES=4 python run.py \
#     --config-path config/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_feat0_lags0_3_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=5000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=false \
#     use_features=false \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     sampler_params.scale=2 \
#     context_length=${cont_length} \
#     do_pretrain=true
# done
#done