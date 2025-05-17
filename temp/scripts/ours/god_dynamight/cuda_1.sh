# # Train TSDiff-Cond on the M4 dataset for regular forecasting


#CUDA_VISIBLE_DEVICES=0 python train_model.py --config-path config/uncond --config-name train_exchange.yaml  wandb.name="exchange_ud3"  pretrain_epochs=300 max_epochs=300 do_pretrain=true

#CUDA_VISIBLE_DEVICES=0 python train_cond_model.py --config-path config/cond --config-name exchange_rate_nips.yaml  wandb.name="exchange_ud0"  pretrain_epochs=200 max_epochs=400 num_samples=20 do_pretrain=true


#CUDA_VISIBLE_DEVICES=0 python refinement_experiment.py --config-path config/refinement/ --config-name exchange_rate_nips-linear.yaml ckpt="diffbyol/diffbyol/exchange_ud0/diff_epoch_99.ckpt"

#CUDA_VISIBLE_DEVICES=0 python tstr_experiment.py --config-path config/tstr/ --config-name exchange_rate_nips.yaml ckpt="diffbyol/diffbyol/exchange_ud0/diff_epoch_99.ckpt"


cont_length=96

for pred_length in 192 96; do
  echo "Running with prediction_length=${pred_length}"
    CUDA_VISIBLE_DEVICES=1 python train_model.py \
    --config-path config/uncond \
    --config-name train_exchange.yaml \
    wandb.name="exchange_feat0_lags0_3_pred${pred_length}_context${cont_length}" \
    pretrain_epochs=4000 \
    max_epochs=100 \
    load_pretrain_epochs=4000 \
    num_samples=100 \
    prediction_length=${pred_length} \
    context_length=${cont_length} \
    use_lags=false \
    use_features=false \
    diffusion_mode=traditional

for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 2100 2200 2300 2400 2500 2600 2700 2800 2900 3000 3100 3200 3300 3400 3500 3600 3700 3800 3900 4000; do
  echo "Running with prediction_length=${pred_length}"
    CUDA_VISIBLE_DEVICES=1 python run.py \
    --config-path config/uncond \
    --config-name train_exchange.yaml \
    wandb.name="exchange_feat0_lags0_3_pred${pred_length}_context${cont_length}" \
    pretrain_epochs=4000 \
    max_epochs=1000 \
    load_pretrain_epochs=${load_epochs} \
    num_samples=100 \
    prediction_length=${pred_length} \
    context_length=${cont_length} \
    use_lags=false \
    use_features=false \
    diffusion_mode=traditional \
    do_pretrain=True
done
done