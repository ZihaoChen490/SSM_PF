#python train_model.py -c configs/train_tsdiff/train_uber_tlc.yaml


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"

CUDA_VISIBLE_DEVICES=6 python train_model.py  --config-path config/uncond --config-name train_solar.yaml wandb.name="solar_uncond_n1" do_pretrain=true  pretrain_epochs=2 max_epochs=3
