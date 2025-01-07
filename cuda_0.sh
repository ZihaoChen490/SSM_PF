# # Train TSDiff-Cond on the M4 dataset for regular forecasting
CUDA_VISIBLE_DEVICES=5  python train_model.py  --config-path config/uncond --config-name train_m4.yaml wandb.name="m4_uncond_n4" #max_epochs=5


# Train TSDiff-Cond on the M4 dataset for regular forecasting
# CUDA_VISIBLE_DEVICES=5  python train_model.py  --config-path config/uncond --config-name train_exchange.yaml wandb.name="exchange_uncond_n0"
