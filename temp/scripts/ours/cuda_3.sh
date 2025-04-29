# 设置基础参数
context_length=96
pred_length=720
device_id=3 # 使用GPU 5
seed=24     # 设置随机种子

# 设置数据集参数
root_path="./temp/datasets/weather"
data_path="weather.csv"
target="OT"  # 目标变量
features="S"  # 多变量模式
dataset="weather"  # 数据集名称

# 运行预训练
echo "Running pretraining with prediction_length=${pred_length}"
OUTDIR=temp/logs/exp_dynamight/weather_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed}
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=${device_id} python run.py \
    --config-path configs/god_dynamight/exp/pretrain/ \
    --config-name train_weather \
    run_mode=pretrain \
    device_config.device=cuda:0 \
    seed=${seed} \
    data.dataset=${dataset} \
    wandb.name=weather_pred${pred_length}_cont${context_length}_pretrain_feat1_lags0_s${seed} \
    data.batch_size=128 \
    data.context_length=${context_length} \
    data.prediction_length=${pred_length} \
    data.num_batches_per_epoch=100 \
    model.type=exp_dynamight \
    model.params.hidden_size=128 \
    model.params.num_layers=4 \
    model.params.dropout=0.1 \
    train.max_epochs=2000 \
    pretrain.epochs=2000 \
    train.learning_rate=1e-3 \
    train.gradient_clip_val=0.5 \
    train.use_validation_set=true \
    model.params.use_features=true \
    data.root_path=${root_path} \
    data.data_path=${data_path} \
    data.target=${target} \
    data.features=${features} \
    train.inverse=false \
    model.params.num_components=5 \
    > "$OUTDIR/train.log" 2>&1


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"



# CUDA_VISIBLE_DEVICES=3 python train_model.py  --config-path config/uncond --config-name train_uber_tlc.yaml wandb.name="uber_ud2" do_pretrain=true  pretrain_epochs=400 max_epochs=400 num_samples=20  #sampler_params.scale=1.2

#CUDA_VISIBLE_DEVICES=3 python train_model.py  --config-path config/uncond --config-name train_uber_tlc.yaml wandb.name="uber_ud14" do_pretrain=true  pretrain_epochs=200 max_epochs=200  #sampler_params.scale=12

#CUDA_VISIBLE_DEVICES=3 python train_cond_model.py  --config-path config/cond --config-name uber_tlc_hourly.yaml wandb.name="uber_cd1" do_pretrain=true  pretrain_epochs=200 max_epochs=200 num_samples=20  #sampler_params.scale=1.2


# CUDA_VISIBLE_DEVICES=3 python refinement_experiment.py --config-path config/refinement/ --config-name uber_tlc_hourly-linear.yaml  wandb.name="uber_ud14"  ckpt="diffbyol/diffbyol/uber_ud14/diff_epoch_199.ckpt"


# CUDA_VISIBLE_DEVICES=3 python tstr_experiment.py --config-path config/tstr/ --config-name uber_tlc_hourly.yaml ckpt="diffbyol/diffbyol/uber_ud14/diff_epoch_199.ckpt"





# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900; do
#      echo "Running with load_epochs=${load_epochs}"
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python run.py \
#     --config-path config/uncond \
#     --config-name train_kdd_cup.yaml \
#     wandb.name="kddcup_feat0_lags1_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="autoregressive"
# done
# done

# cont_length=96

# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python train_model.py \
#     --config-path configs/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=4000 \
#     max_epochs=2000 \
#     load_pretrain_epochs=3000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=False \
#     use_features=False \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     sampler_params.scale=2 \
#     context_length=${cont_length}


# # for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
# # #  echo "Running with prediction_length=${pred_length}"
# #     CUDA_VISIBLE_DEVICES=3 python run.py \
# #     --config-path config/uncond \
# #     --config-name train_traffic.yaml \
# #     wandb.name="traffic_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
# #     pretrain_epochs=4000 \
# #     max_epochs=100 \
# #     load_pretrain_epochs=${load_epochs} \
# #     num_samples=100 \
# #     prediction_length=${pred_length} \
# #     context_length=${cont_length} \
# #     use_lags=False \
# #     use_features=False \
# #     diffusion_mode="traditional" \
# #     sampler=ddpm \
# #     sampler_params.scale=2
# # done
# done





# export CUDA_VISIBLE_DEVICES=3


# pred_length=192
# cont_length=96
# # Autoformer‐style pipeline
#     CUDA_VISIBLE_DEVICES=3 python run.py \
#     --config-path configs/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat0_lags0_5_pred${pred_length}_context${cont_length}" \
#     loader=auto_ts_lib \
#         dataset=custom \
#              root_path=./temp/datasets/traffic/ \
#              data_path=traffic.csv \
#              target=OT \
#              pred_len=${pred_length}  \
#              do_pretrain=true \
#             pretrain_epochs=1000 \
#             max_epochs=200 \
#         load_pretrain_epochs=1000 \
#         num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="traditional" \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} \
#     do_pretrain=True




