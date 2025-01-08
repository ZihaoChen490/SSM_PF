# # Train TSDiff-Cond on the M4 dataset for regular forecasting
CUDA_VISIBLE_DEVICES=0  python train_model.py  --config-path config/uncond --config-name train_m4.yaml wandb.name="m4_uncond_n3" pretrain_epochs=100 max_epochs=300 #do_pretrain=true

#CUDA_VISIBLE_DEVICES=4 python guidance_experiment.py --config-path config/guidance --config-name  guidance_electricity.yaml ckpt=/nethome/zchen959/great-explosion-murder-god-dynamight/diffbyol/diffbyol/chen_experiment_3/best_checkpoint.ckpt

# Train TSDiff-Cond on the M4 dataset for regular forecasting
# CUDA_VISIBLE_DEVICES=5  python train_model.py  --config-path config/uncond --config-name train_exchange.yaml wandb.name="exchange_uncond_n0"
