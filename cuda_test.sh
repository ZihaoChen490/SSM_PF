#CUDA_VISIBLE_DEVICES=4 python forecast.py --config-path config/uncond --config-name train_electricity.yaml wandb.name=chen_experiment_4 #sampler=csm

CUDA_VISIBLE_DEVICES=4 python forecast.py --config-path config/cond --config-name m4_hourly.yaml wandb.name=m4_uncond_forecast #sampler=csm
