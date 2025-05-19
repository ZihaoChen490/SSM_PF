# 设置基础参数
context_length=96
pred_length=192
device_id=3 # 使用GPU 5
seed=64     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/weather"
data_path="weather.csv"
target="OT"  # 目标变量
features="M"  # 多变量模式
dataset="weather"  # 数据集名称


for pred_length in 96 192 336 720; do
# 运行预训练
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=./temp/logs/exp_dynamight/weather_pred${pred_length}_cont${context_length}_pretrain_s${seed}_${features}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_weather \
    run_mode=pretrain \
    model.encoder_type=dpvae \
    num_features=5 \
    model.params.diffusion_mode=traditional \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=weather_pred${pred_length}_cont${context_length}_pretrain_s${seed}_${features} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    diffusion.epochs=200 \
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
    model.params.num_components=7
    #> "$OUTDIR/train_${pred_length}.log" 2>&1
done

