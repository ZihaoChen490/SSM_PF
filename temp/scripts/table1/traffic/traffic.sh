# 设置基础参数
context_length=96
pred_length=720
device_id=4,5  # 使用GPU 0和1
seed=24     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/traffic"
data_path="traffic.csv"
target="OT"  # 目标变量
features="M"  # 多变量模式
dataset="traffic"  # 数据集名称

# 运行预训练
<<<<<<< HEAD
for pred_length in 96; do
=======
for pred_length in 720; do
>>>>>>> 72decdaff8bde33cf074386f3143f504a132d92d
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/traffic_pred${pred_length}_cont${context_length}_s${seed}_M
mkdir -p "$OUTDIR"
    CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_traffic \
    run_mode=pretrain \
    model.encoder_type=mixture \
<<<<<<< HEAD
    pretrain.load_pretrain_epochs=30 \
    model.params.diffusion_mode=traditional \
    device_config.use_multi_gpu=true \
    device_config.devices=\'4,5\' \
=======
    pretrain.load_pretrain_epochs=15 \
    model.params.diffusion_mode=traditional \
    device_config.use_multi_gpu=true \
    device_config.devices=\'4,5,6,7\' \
>>>>>>> 72decdaff8bde33cf074386f3143f504a132d92d
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=traffic_pred${pred_length}_cont${context_length}_s${seed}_M \
    data.batch_size=512 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
<<<<<<< HEAD
    train.max_epochs=100 \
    pretrain.epochs=100 \
=======
    train.max_epochs=15 \
    pretrain.epochs=15 \
>>>>>>> 72decdaff8bde33cf074386f3143f504a132d92d
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.use_validation_set=true \
    model.params.use_features=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    model.params.num_components=5 \
    train.inverse=false
done
#    > "$OUTDIR/train_${pred_length}.log" 2>&1
