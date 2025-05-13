# 设置基础参数
context_length=336
pred_length=96
device_id=1,2,3 # 使用GPU 5
seed=998     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/weather"
data_path="weather3.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="weather"  # 数据集名称


for pred_length in 336; do
# 运行预训练
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/weather_pred${pred_length}_cont${context_length}_pretrain_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_weather \
    run_mode=pretrain \
    pretrain.load_pretrain_epochs=1 \
    model.encoder_type=dpvae \
    model.params.diffusion_mode=traditional \
    device_config.use_multi_gpu=true \
    device_config.devices=\'1,2,3\' \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=weather_pred${pred_length}_cont${context_length}_pretrain_s${seed} \
    data.batch_size=32 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    model.params.use_features=true \
    train.max_epochs=100 \
    pretrain.epochs=100 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=1.0 \
    train.inverse=false \
    train.use_validation_set=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    model.params.num_components=7
done
#> "$OUTDIR/train_${pred_length}.log" 2>&1

