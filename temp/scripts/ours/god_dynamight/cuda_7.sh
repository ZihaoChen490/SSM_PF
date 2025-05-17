
#for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#  echo "Running with load_epochs=${load_epochs}"
# for pred_length in 96; do
#   echo "Running with prediction_length=${pred_length}"
#   CUDA_VISIBLE_DEVICES=7 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_ud1_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     sampler="ddpm" \
#     scale=1.0
# done
#done
export CUDA_LAUNCH_BLOCKING=7
export TORCH_USE_CUDA_DSA=7

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#   echo "Running with load_epochs=${load_epochs}"
cont_length=96

for pred_length in 336; do
  echo "Running with prediction_length=${pred_length}"
    CUDA_VISIBLE_DEVICES=7 python run.py \
    --config-path configs/uncond \
    --config-name train_ETTm2.yaml \
    wandb.name="ETTm2_feat0_lags0_3_pred${pred_length}_context${cont_length}" \
    loader=auto_ts_lib \
    root_path=./temp/datasets/ETT-small \
    data_path=ETTm2.csv \
    pred_len=${pred_length}  \
    pretrain_epochs=1000 \
    max_epochs=500 \
    load_pretrain_epochs=2000 \
    num_samples=100 \
    prediction_length=${pred_length} \
    diffusion_mode=autoregressive \
    use_lags=false \
    use_features=false \
    context_length=${cont_length} 

  # for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 2100 2200 2300 2400 2500 2600 2700 2800 2900 3000 3100 3200 3300 3400 3500 3600 3700 3800 3900 4000; do
  #   CUDA_VISIBLE_DEVICES=7 python run.py \
  #   --config-path configs/uncond \
  #   --config-name train_ETTm2.yaml \
  #   wandb.name="ETTm2_feat0_lags0_3_pred${pred_length}_context${cont_length}" \
  #   pretrain_epochs=4000 \
  #   max_epochs=500 \
  #   load_pretrain_epochs=${load_epochs} \
  #   num_samples=100 \
  #   prediction_length=${pred_length} \
  #   diffusion_mode=autoregressive \
  #   use_lags=false \
  #   use_features=false \
  #   context_length=${cont_length} \
  #   do_pretrain=true
  #   done
done
# done


# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#   CUDA_VISIBLE_DEVICES=7 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_solar.yaml \
#     wandb.name="solar_ud0_pred${pred_length}" \
#     pretrain_epochs=700 \
#     max_epochs=1000 \
#     load_pretrain_epochs=700 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=True
# done