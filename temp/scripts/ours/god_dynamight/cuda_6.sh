

#for load_epochs in 100 150 200 250 300 350 400 500; do
#  echo "Running with load_epochs=${load_epochs}"
# for pred_length in 96; do
#   echo "Running with prediction_length=${pred_length}"
#   CUDA_VISIBLE_DEVICES=6 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_ud1_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=20 \
#     prediction_length=${pred_length}
# done
#done


# for load_epochs in 100 200 300 400 500 600 700 800 900 1000; do
#  echo "Running with load_epochs=${load_epochs}"
# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python run.py \
#     --config-path config/uncond \
#     --config-name train_ETTm1.yaml \
#     wandb.name="ETTm1_ud1_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=25 \
#     prediction_length=${pred_length}
# done
# done

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#  echo "Running with load_epochs=${load_epochs}"
# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_feat1_lags0_0_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=False \
#     use_features=True \
#     consistency_mode=False \
#     sampler="auto_ddpm" \
#     sampler_params.scale=1.0 \
#     diffusion_mode=autoregressive
# done
#done


cont_length=96

for pred_length in 720; do
  echo "Running with prediction_length=${pred_length}"
    CUDA_VISIBLE_DEVICES=6 python run.py \
    --config-path configs/uncond \
    --config-name train_ETTm1.yaml \
    wandb.name="ETTm1_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
    loader=auto_ts_lib \
    root_path=./temp/datasets/ETT-small \
    data_path=ETTm1.csv \
    pred_len=${pred_length}  \
    pretrain_epochs=5000 \
    max_epochs=100 \
    load_pretrain_epochs=4000 \
    num_samples=100 \
    prediction_length=${pred_length} \
    diffusion_mode=autoregressive \
    use_lags=False \
    use_features=False \
    context_length=${cont_length}

# for load_epochs in $(seq 100 100 5000); do
#     CUDA_VISIBLE_DEVICES=6 python run.py \
#     --config-path config/uncond \
#     --config-name train_ETTm1.yaml \
#     wandb.name="ETTm1_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=5000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} \
#     do_pretrain=True
#     done
done



# cont_length=96

# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=false \
#     use_features=false \
#     context_length=${cont_length}

#    for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#     CUDA_VISIBLE_DEVICES=6 python run.py \
#     --config-path config/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=false \
#     use_features=false \
#     context_length=${cont_length} \
#     do_pretrain=True
#     done
# done


# cont_length=96


# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat1_lags1_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=3000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=3000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=true \
#     use_lags=true \
#     do_pretrain=true

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 2100 2200 2300 2400 2500 2600 2700 2800 2900 3000; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=6 python run.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_feat1_lags1_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=3000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=true \
#     use_lags=true \
#     do_pretrain=true
# done
# done