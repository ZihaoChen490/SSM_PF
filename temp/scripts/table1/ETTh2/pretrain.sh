# 设置基础参数
context_length=96
device_id=6 # 使用GPU 5
seed=42     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/ETT-small"
data_path="ETTh2.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="ETTh2"  # 数据集名称


for pred_length in 336; do
# 运行预训练d
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/ETTh2_pred${pred_length}_cont${context_length}_s${seed}_${features}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_ETTh2 \
    run_mode=test_pretrain \
    model.params.use_warmup_padding=false \
    pretrain.load_pretrain_epochs=null \
    train.precision_mode=mixed16 \
    num_features=5 \
    model.encoder_type=dpvae \
    model.params.diffusion_mode=traditional \
    device_config.use_multi_gpu=false \
    device_config.devices=\'1\' \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=ETTh2_pred${pred_length}_cont${context_length}_s${seed}_${features} \
    data.batch_size=8 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=null \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    model.params.use_features=true \
    model.params.num_components=4 \
    train.max_epochs=250 \
    pretrain.epochs=250 \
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

