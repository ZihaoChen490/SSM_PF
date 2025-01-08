#python train_model.py -c configs/train_tsdiff/train_uber_tlc.yaml


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"

CUDA_VISIBLE_DEVICES=1 python train_model.py --config-path config/uncond --config-name train_electricity.yaml  wandb.name="electricity_n2"  pretrain_epochs=100 max_epochs=100 num_samples=20  #ckpt=/dyer/zchen959-backup/tsdiff/1230/great-explosion-murder-god-dynamight/diffbyol/diffbyol/chen_experiment_4/best_checkpoint.ckpt
