# 设置基础参数
context_length=96
device_id=2 # 使用GPU 5
seed=123     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/ETT-small"
data_path="ETTm2.csv"
target="OT"  # 目标变量
features="M"  # 多变量模式
dataset="ETTm2"  # 数据集名称
diffusion_mode="traditional" # 传统扩散模式

for pred_length in 336; do
# 运行预训练d
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/ETTm2_pred${pred_length}_cont${context_length}_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_ETTm2 \
    run_mode=pretrain \
    model.encoder_type=dpvae \
    model.params.diffusion_mode=${diffusion_mode} \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=ETTm2_pred${pred_length}_cont${context_length}_s${seed} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    model.params.use_features=true \
<<<<<<< HEAD
    model.params.num_components=5 \
    train.max_epochs=2000 \
    pretrain.epochs=2000 \
=======
    model.params.num_components=7 \
    train.max_epochs=1000 \
    pretrain.epochs=1000 \
>>>>>>> 60ff144f419f7b9e124d3a14e23f033eab55b8ac
    diffusion.epochs=1000 \
    finetune.epochs=1000 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=0.5 \
    train.inverse=false \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features}
    # > "$OUTDIR/train_${pred_length}.log" 2>&1
done

