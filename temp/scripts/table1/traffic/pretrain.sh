# 设置基础参数
context_length=96
pred_length=720
device_id="6,7"  # 使用GPU 0和1
seed=24     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/traffic"
data_path="traffic.csv"
target="OT"  # 目标变量
features="M"  # 多变量模式
dataset="traffic"  # 数据集名称

# 运行预训练
for pred_length in 96; do
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/traffic_pred${pred_length}_cont${context_length}_s${seed}_M
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_traffic \
    run_mode=test_pretrain \
    model.encoder_type=mixture \
    pretrain.load_pretrain_epochs=null \
    model.params.diffusion_mode=traditional \
    device_config.use_multi_gpu=true \
    device_config.gpu_type=cuda \
    device_config.use_gpu=true \
    device_config.devices=\'6,7\' \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=traffic_pred${pred_length}_cont${context_length}_s${seed}_M \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    train.max_epochs=600 \
    train.precision_mode=float32\
    pretrain.epochs=600 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.use_validation_set=true \
    model.params.use_features=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    model.params.num_components=7 \
    train.inverse=false
done
#    > "$OUTDIR/train_${pred_length}.log" 2>&1
