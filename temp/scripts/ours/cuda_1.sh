#python train_model.py -c configs/train_tsdiff/train_uber_tlc.yaml


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"

#CUDA_VISIBLE_DEVICES=1 python forecast.py --config-path config/uncond --config-name train_electricity.yaml  wandb.name="electricity_n1"  pretrain_epochs=200 max_epochs=400 num_samples=20 sampler_params.scale=0.8
 #ckpt=/dyer/zchen959-backup/tsdiff/1230/great-explosion-murder-god-dynamight/diffbyol/diffbyol/chen_experiment_4/best_checkpoint.ckpt

#CUDA_VISIBLE_DEVICES=2 python train_model.py --config-path config/uncond --config-name train_electricity.yaml  wandb.name="electricity_nn1"  pretrain_epochs=200 max_epochs=400 num_samples=20 

# CUDA_VISIBLE_DEVICES=1 python forecast.py --config-path config/cond --config-name electricity_nips.yaml  wandb.name="electricity_cd_ldm1"  pretrain_epochs=200 max_epochs=400 num_samples=20 do_pretrain=true
# CUDA_VISIBLE_DEVICES=1 python train_model.py --config-path config/uncond --config-name train_exchange.yaml  wandb.name="exchange_ud1"  do_pretrain=true pretrain_epochs=500 max_epochs=300 #num_samples=20 sampler_params.scale=0.8


# CUDA_VISIBLE_DEVICES=1 python train_model.py --config-path config/uncond --config-name train_electricity.yaml  wandb.name="electricity_ud9"  pretrain_epochs=200 max_epochs=200 num_samples=20 

#CUDA_VISIBLE_DEVICES=1 python train_cond_model.py --config-path config/cond --config-name electricity_nips.yaml  wandb.name="electricity_cd0"  pretrain_epochs=200 max_epochs=400 num_samples=20 #do_pretrain=true

#CUDA_VISIBLE_DEVICES=1 python refinement_experiment.py --config-path config/refinement/ --config-name electricity_nips-linear.yaml  wandb.name="electricity_ud9"  ckpt="diffbyol/diffbyol/electricity_ud9/diff_epoch_199.ckpt"


#CUDA_VISIBLE_DEVICES=1 python tstr_experiment.py --config-path config/tstr/ --config-name electricity_nips.yaml ckpt="diffbyol/diffbyol/electricity_ud9/diff_epoch_199.ckpt"

# cont_length=96

# #for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=1 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_feat1_lags0_0_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_lags=False \
#     use_features=True \
#     diffusion_mode=traditional

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=1 python run.py \
#     --config-path config/uncond \
#     --config-name train_exchange.yaml \
#     wandb.name="exchange_feat1_lags0_0_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_lags=False \
#     use_features=True \
#     diffusion_mode=traditional
# done
# done

#done


# cont_length=96

# for pred_length in 192; do
#   # echo "Running with prediction_length=${pred_length}"
#   #   CUDA_VISIBLE_DEVICES=1 python train_model.py \
#   #   --config-path config/uncond \
#   #   --config-name train_electricity.yaml \
#   #   wandb.name="electricity_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#   #   pretrain_epochs=4000 \
#   #   max_epochs=500 \
#   #   load_pretrain_epochs=4000 \
#   #   num_samples=100 \
#   #   prediction_length=${pred_length} \
#   #   use_lags=False \
#   #   use_features=False \
#   #   diffusion_mode="traditional" \
#   #   sampler=ddpm \
#   #   sampler_params.scale=2 \
#   #   context_length=${cont_length}


# for load_epochs in 4000; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=1 python run.py \
#     --config-path config/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=3000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=False \
#     use_features=False \
#     diffusion_mode="traditional" \
#     sampler=ddpm \
#     context_length=${cont_length} \
#     sampler_params.scale=2
# done
# done



cont_length=96




for pred_length in 336 720; do
  echo "Running with prediction_length=${pred_length}"
    CUDA_VISIBLE_DEVICES=1 python train_model.py \
    --config-path config/uncond \
    --config-name train_ETTm1.yaml \
    wandb.name="ETTm1_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
    pretrain_epochs=3000 \
    max_epochs=2000 \
    load_pretrain_epochs=3000 \
    num_samples=100 \
    prediction_length=${pred_length} \
    diffusion_mode="traditional" \
    use_lags=False \
    use_features=False \
    context_length=${cont_length}

for load_epochs in $(seq 100 100 3000); do
    echo "Running with prediction_length=${pred_length}"
        CUDA_VISIBLE_DEVICES=1 python run.py \
        --config-path config/uncond \
        --config-name train_ETTm1.yaml \
        wandb.name="ETTm1_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
        pretrain_epochs=3000 \
        max_epochs=1000 \
        load_pretrain_epochs=${load_epochs} \
        num_samples=100 \
        prediction_length=${pred_length} \
        diffusion_mode=autoregressive \
        use_lags=False \
        use_features=False \
        context_length=${cont_length} 
    done
done