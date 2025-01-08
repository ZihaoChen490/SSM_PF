#CUDA_VISIBLE_DEVICES=4 python forecast.py --config-path config/uncond --config-name train_electricity.yaml wandb.name=chen_experiment_4 #sampler=csm

#CUDA_VISIBLE_DEVICES=4 python forecast.py --config-path config/cond --config-name m4_hourly.yaml wandb.name=m4_uncond_forecast #sampler=csm


CUDA_VISIBLE_DEVICES=6 python guidance_experiment.py --config-path config/guidance --config-name  guidance_electricity.yaml ckpt=diffbyol/diffbyol/m4_uncond_n3/best_checkpoint.ckpt

#CUDA_VISIBLE_DEVICES=6 python refinement_experiment.py --config-path config/refinement --config-name  electricity_nips-linear.yaml ckpt=/nethome/zchen959/great-explosion-murder-god-dynamight/diffbyol/diffbyol/m4_uncond_forecast/best_checkpoint.ckpt