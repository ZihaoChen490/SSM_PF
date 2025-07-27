# 设置基础参数
context_length=336
device_id=6 # 使用GPU 5
seed=42     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/exchange_rate"
data_path="exchange_rate.csv"
target="OT"  # 目标变量
features="M"  # 多变量模式
dataset="exchange_rate"  # 数据集名称
for run_mode in "pretrain" "test_pretrain"; do
for pred_length in 336 720; do
# 运行预训练d
OUTDIR=./temp/logs/exp_dynamight/exchange_pred${pred_length}_cont${context_length}_s${seed}_${features}
mkdir -p "$OUTDIR"
  echo "OUTDIR is ${OUTDIR}, run mode is ${run_mode}"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/exp/pretrain/ \
    --config-name train_exchange \
    run_mode=${run_mode} \
    train.precision_mode=float64 \
    train.use_amp=false \
    model.encoder_type=dpvae \
    wandb.enable=false \
    num_features=5 \
    pretrain.load_pretrain_epochs=1 \
    model.params.diffusion_mode=autoregressive \
    device_config.use_multi_gpu=false \
    device_config.devices=\'4\' \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=exchange_pred${pred_length}_cont${context_length}_s${seed}_${features} \
    model.params.enc_in=1 \
    model.params.c_out=1 \
    num_channels=1 \
    data.channel_group_size=1 \
    train.check_val_every_n_epoch=2 \
    train.eval_every=2 \
    data.batch_size=8 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=null \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.5 \
    model.params.use_features=true \
    model.params.num_components=7 \
    train.max_epochs=200 \
    pretrain.epochs=200 \
    diffusion.epochs=10 \
    finetune.epochs=10 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.inverse=false \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    > "$OUTDIR/${run_mode}_${pred_length}.log" 2>&1
done
done