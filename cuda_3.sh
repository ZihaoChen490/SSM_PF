#python train_model.py -c configs/train_tsdiff/train_uber_tlc.yaml


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"

CUDA_VISIBLE_DEVICES=3 python train_model.py  --config-path config/uncond --config-name train_solar.yaml wandb.name="solar_uncond_n2" do_pretrain=true  pretrain_epochs=200 max_epochs=600
