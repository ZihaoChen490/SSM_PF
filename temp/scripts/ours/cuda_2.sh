# 设置基础参数
context_length=96
pred_length=720
device_id=2 # 使用GPU 5
seed=24     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/ETT-small"
data_path="ETTm2.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="ETTm2"  # 数据集名称

# 运行预训练
for pred_length in 336 192 96; do
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/ETTm2_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_ETTm2 \
    run_mode=pretrain \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=ETTm2_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    train.max_epochs=1000 \
    pretrain.epochs=1000 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=0.5 \
    train.use_validation_set=true \
    model.params.use_features=True \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    train.inverse=false
    > "$OUTDIR/pretrain_${pred_length}.log" 2>&1
done

# for load_epochs in 200 300 400; do
#       echo "Running with load_epochs=${load_epochs}"
# for pred_length in 96; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=2 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_ud0_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=25 \
#     prediction_length=${pred_length}
# done
#done


#for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do

#for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=2 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_feat0_lags0_0_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_lags=False \
#     use_features=False \
#     diffusion_mode=traditional
# done
#done
# cont_length=96


# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=2 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_ETTh1.yaml \
#     wandb.name="ETTh1_feat0_lags0_0_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=false \
#     use_features=false \
#     context_length=${cont_length} 

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=2 python run.py \
#     --config-path config/uncond \
#     --config-name train_ETTh1.yaml \
#     wandb.name="ETTh1_feat0_lags0_0_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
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




# cont_length=96


# for pred_length in 96; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=2 python train_model.py \
#     --config-path configs/uncond \
#     --config-name train_solar.yaml \
#     wandb.name="solar_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=500 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=false \
#     use_features=false \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     sampler_params.scale=2 \
#     context_length=${cont_length} 


# # for load_epochs in $(seq 100 100 4000); do
# #   echo "Running with prediction_length=${pred_length}"
# #     CUDA_VISIBLE_DEVICES=2 python run.py \
# #     --config-path config/uncond \
# #     --config-name train_solar.yaml \
# #     wandb.name="solar_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
# #     pretrain_epochs=4000 \
# #     max_epochs=100 \
# #     load_pretrain_epochs=${load_epochs} \
# #     num_samples=100 \
# #     prediction_length=${pred_length} \
# #     diffusion_mode=autoregressive \
# #     use_lags=false \
# #     use_features=false \
# #     context_length=${cont_length} 
# # done
# done


# export CUDA_VISIBLE_DEVICES=2


# pred_length=96
# cont_length=96
# # Autoformer‐style pipeline
#     CUDA_VISIBLE_DEVICES=2 python run.py \
#     --config-path configs/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     loader=auto_ts_lib \
#         dataset=custom \
#              root_path=./temp/datasets/electricity/ \
#              data_path=electricity.csv \
#              target=OT \
#              pred_len=${pred_length}  \
#              do_pretrain=true \
#             pretrain_epochs=1000 \
#             max_epochs=200 \
#         load_pretrain_epochs=1000 \
#         num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="traditional" \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} \
#     do_pretrain=True


# cont_length=96

# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=2 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=False \
#     use_features=False \
#     diffusion_mode="autoregressive" \
#     sampler=auto_ddpm \
#     sampler_params.scale=2 \
#     context_length=${cont_length}
# done

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
# #  echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python run.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_lags=False \
#     use_features=False \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     sampler_params.scale=2
# done
#done