#python train_model.py -c configs/train_tsdiff/train_uber_tlc.yaml


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"

CUDA_VISIBLE_DEVICES=6 python train_cond_model.py  --config-path config/cond --config-name m4_hourly.yaml wandb.name="m4_holy_cond_n2" do_pretrain=true
