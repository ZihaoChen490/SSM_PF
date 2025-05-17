# 设置基础参数
context_length=96
pred_length=192
device_id=7 # 使用GPU 5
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
OUTDIR=./temp/logs/exp_dynamight/ETTh1_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/diffusion/ \
    --config-name train_ETTh1\
    run_mode=diffusion \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=ETTh1_pred${pred_length}_cont${context_length}_diff_feat1_lags0_s${seed} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    train.max_epochs=1000 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=0.5 \
    train.use_validation_set=true \
    pretrain.epochs=2000 \
    pretrain.load_pretrain_epochs=2000 \
    diffusion.epochs=1000 \
    diffusion.load_epochs=1000 \
    diffusion.sampler=DDPM \
    diffusion.sampler_params.num_samples=100 \
    diffusion.mode=${diffusion_mode} \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features}
     > "$OUTDIR/diff_${diffusion_mode}_train.log" 2>&1

