# 设置基础参数
context_length=96
pred_length=96
device_id=0,1 # 使用GPU 5
seed=42     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/traffic"
data_path="traffic.csv"
target="OT"  # 目标变量
features="M"  # 多变量模式
dataset="traffic"  # 数据集名称


for pred_length in 720; do
# 运行预训练
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/traffic_pred${pred_length}_cont${context_length}_pretrain_s${seed}_M
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_traffic \
    run_mode=pretrain \
    model.encoder_type=mixture \
    model.params.diffusion_mode=traditional \
    device_config.use_multi_gpu=true \
    device_config.devices=\'0,1\' \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=traffic_pred${pred_length}_cont${context_length}_pretrain_s${seed}_M \
    data.batch_size=32 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    model.params.use_features=true \
    train.max_epochs=500 \
    pretrain.epochs=500 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.inverse=false \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    model.params.num_components=8
    #> "$OUTDIR/train_${pred_length}.log" 2>&1
done

# export CUDA_VISIBLE_DEVICES=2


# pred_length=192
# cont_length=96
# # Autoformer‐style pipeline
#     CUDA_VISIBLE_DEVICES=0 python run.py \
#     --config-path configs/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     loader=auto_ts_lib \
#     root_path=./temp/datasets/ETT-small \
#     data_path=traffic.csv \
#     pred_len=${pred_length}  \
#     do_pretrain=true \
#     pretrain_epochs=800 \
#     max_epochs=200 \
#     load_pretrain_epochs=800 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="traditional" \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} \
#     do_pretrain=True
