# # Train TSDiff-Cond on the M4 dataset for regular forecasting
#CUDA_VISIBLE_DEVICES=0  python forecast.py  --config-path config/uncond --config-name train_m4.yaml wandb.name="m4_uncond_nn1" pretrain_epochs=400 max_epochs=300  sampler_params.scale=1200 ckpt_path=great-explosion-murder-god-dynamight/diffbyol/diffbyol/m4_uncond_nn1/best_checkpoint.ckpt


CUDA_VISIBLE_DEVICES=0 python train_model.py --config-path config/uncond --config-name train_traffic.yaml   wandb.name="traffic_ud_ldm1" pretrain_epochs=200 max_epochs=400 num_samples=20
# CUDA_VISIBLE_DEVICES=0  python forecast.py  --config-path config/uncond --config-name train_m4.yaml wandb.name="m4_uncond_nn2" pretrain_epochs=500 max_epochs=1000 # ckpt_path=great-explosion-murder-god-dynamight/diffbyol/diffbyol/m4_uncond_nn1/best_checkpoint.ckpt

#do_pretrain=true

#CUDA_VISIBLE_DEVICES=4 python guidance_experiment.py --config-path config/guidance --config-name  guidance_electricity.yaml ckpt_path=/nethome/zchen959/great-explosion-murder-god-dynamight/diffbyol/diffbyol/chen_experiment_3/best_checkpoint.ckpt

# Train TSDiff-Cond on the M4 dataset for regular forecasting
# CUDA_VISIBLE_DEVICES=5  python train_model.py  --config-path config/uncond --config-name train_exchange.yaml wandb.name="exchange_uncond_n0"
