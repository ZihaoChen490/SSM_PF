cont_length=96

for pred_length in 720; do

for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#  echo "Running with prediction_length=${pred_length}"
    CUDA_VISIBLE_DEVICES=7 python run.py \
    --config-path config/uncond \
    --config-name train_traffic.yaml \
    wandb.name="traffic_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
    pretrain_epochs=4000 \
    max_epochs=100 \
    load_pretrain_epochs=${load_epochs} \
    num_samples=100 \
    prediction_length=${pred_length} \
    context_length=${cont_length} \
    use_lags=False \
    use_features=False \
    diffusion_mode="traditional" \
    sampler=ddpm \
    sampler_params.scale=2
done
done
# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=1 python run.py \
#     --config-path config/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=False \
#     use_features=False \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     context_length=${cont_length} \
#     sampler_params.scale=2
# done
# done