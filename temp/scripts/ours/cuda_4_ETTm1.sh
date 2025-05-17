# 设置基础参数
context_length=96
pred_length=720
device_id=4 # 使用GPU 5
seed=24     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/ETT-small"
data_path="ETTm1.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="ETTm1"  # 数据集名称

# 运行预训练
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/ETTm1_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_ETTm1 \
    run_mode=diffusion \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=ETTm1_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    model.params.num_components=4 \
    model.params.use_features=true \
    diffusion.epochs=1000 \
    model.params.diffusion_mode=traditional \
    train.max_epochs=1500 \
    data.num_batches_per_epoch=100 \
    data.num_workers=16 \
    pretrain.epochs=1500 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=0.5 \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    train.inverse=true
    > "$OUTDIR/train.log" 2>&1


# export CUDA_VISIBLE_DEVICES=2


# pred_length=192
# cont_length=96
# # Autoformer‐style pipeline
#     CUDA_VISIBLE_DEVICES=0 python run.py \
#     --config-path configs/uncond \
#     --config-name train_ETTm1.yaml \
#     wandb.name="ETTm1_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     loader=auto_ts_lib \
#     root_path=./temp/datasets/ETT-small \
#     data_path=ETTm1.csv \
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
