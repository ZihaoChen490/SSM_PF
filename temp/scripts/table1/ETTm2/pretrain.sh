# 设置基础参数
context_length=96
device_id=3 # 使用GPU 5
seed=24     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/ETT-small"
data_path="ETTm2.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="ETTm2"  # 数据集名称

for pred_length in 96; do

echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/ETTm2_pred${pred_length}_cont${context_length}_s${seed}_${features}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_ETTm2 \
    run_mode=pretrain \
    train.precision_mode=mixed16 \
    pretrain.load_pretrain_epochs=2 \
    num_features=5 \
    pretrain.load_pretrain_epochs=10 \
    model.params.use_warmup_padding=false \
    model.encoder_type=dpvae \
    model.params.diffusion_mode=traditional \
    device_config.use_multi_gpu=false \
    device_config.devices=\'7\' \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=ETTm2_pred${pred_length}_cont${context_length}_s${seed}_${features} \
    data.batch_size=8 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=50 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    model.params.use_features=true \
    model.params.num_components=5 \
    train.max_epochs=1000 \
    train.use_amp=true \
    pretrain.epochs=1000 \
    diffusion.epochs=10 \
    finetune.epochs=10 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.inverse=false \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features}
done
# > "$OUTDIR/train_${pred_length}.log" 2>&1

