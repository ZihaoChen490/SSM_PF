# 设置基础参数
context_length=96
pred_length=720
device_id=0 # 使用GPU 5
seed=64     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/traffic"
data_path="traffic.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="traffic"  # 数据集名称

# 运行预训练
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/traffic_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_traffic \
    run_mode=test_pretrain \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=traffic_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    train.max_epochs=1000 \
    pretrain.epochs=1200 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=0.5 \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    model.params.use_features=true \
    train.inverse=false
    > "$OUTDIR/train.log" 2>&1

# cont_length=96


# for pred_length in 720 336; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=0 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags1_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=3000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=3000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=false \
#     use_lags=true \
#     do_pretrain=true

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 2100 2200 2300 2400 2500 2600 2700 2800 2900 3000; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=0 python run.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags1_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=3000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=false \
#     use_lags=true \
#     do_pretrain=true
# done
# done


# export CUDA_VISIBLE_DEVICES=3


# pred_length=192
# cont_length=96
# # Autoformer‐style pipeline
#     CUDA_VISIBLE_DEVICES=3 python run.py \
#     --config-path configs/uncond \
#     --config-name train_ETTm1.yaml \
#     wandb.name="ETTh2_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     loader=auto_ts_lib \
#              root_path=./temp/datasets/ETT-small \
#              data_path=ETTm1.csv \
#              pred_len=${pred_length}  \
#              do_pretrain=true \
#             pretrain_epochs=1000 \
#             max_epochs=200 \
#         load_pretrain_epochs=800 \
#         num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="traditional" \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} \
#     do_pretrain=True
