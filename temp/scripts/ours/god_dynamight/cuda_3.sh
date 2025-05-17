# 设置基础参数
context_length=96
pred_length=720
device_id=3 # 使用GPU 5
seed=100     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/traffic"
data_path="traffic.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="traffic"  # 数据集名称

# 运行预训练
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/god_dynamight/traffic_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_traffic \
    run_mode=pretrain \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=traffic_pred${pred_length}_cont${context_length}_pretrain_s${seed} \
    data.batch_size=128 \
    model.encoder_type=mixture\
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    train.max_epochs=500 \
    pretrain.epochs=500 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    model.params.use_features=true \
    train.inverse=true
    > "$OUTDIR/train.log" 2>&1

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#   echo "Running with load_epochs=${load_epochs}"
# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python run.py \
#     --config-path config/uncond \
#     --config-name train_solar.yaml \
#     wandb.name="solar_ud1_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive
# done
# done

#Test MSE: 0.48469582200050354, Test MAE: 0.4352550804615021


# cont_length=96

# for pred_length in 720 336; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=false \
#     use_features=false \
#     diffusion_mode="traditional" \
#     context_length=${cont_length} \
#     sampler=ddpm \
#     sampler_params.scale=2

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python run.py \
#     --config-path config/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=false \
#     use_features=false \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     sampler_params.scale=2 \
#     context_length=${cont_length}
# done
# done



# cont_length=96

# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python train_model.py \
#     --config-path configs/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     root_path=temp/datasets/traffic/ \
#     data_path=traffic.csv \
#     pretrain_epochs=1000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=1000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=false \
#     use_lags=false \
#     do_pretrain=true
    #dataset=custom \

# for load_epochs in $(seq 100 100 5000); do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python run.py \
#     --config-path config/uncond \
#     --config-name train_solar.yaml \
#     wandb.name="solar_feat1_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=5000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=true \
#     use_lags=false \
#     do_pretrain=true
# done
#done