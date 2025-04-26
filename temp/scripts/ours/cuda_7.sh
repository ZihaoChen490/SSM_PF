#python train_model.py -c configs/train_tsdiff/train_uber_tlc.yaml


#CUDA_VISIBLE_DEVICES=5 python train_model.py --config-path config/uncond --config-name train_solar.yaml   wandb.name="m4_uncond_forecast"

#CUDA_VISIBLE_DEVICES=3 python train_model.py  --config-path config/uncond --config-name train_uber_tlc.yaml wandb.name="uber_uncond_nn1" do_pretrain=true  pretrain_epochs=300 max_epochs=600 num_samples=20 #sampler_params.scale=1.2


#CUDA_VISIBLE_DEVICES=7 python train_model.py --config-path config/uncond --config-name train_wiki.yaml  wandb.name="wiki_uncond_flow1"  pretrain_epochs=250 max_epochs=500 num_samples=20 do_pretrain=true

#CUDA_VISIBLE_DEVICES=7 python refinement_experiment.py --config-path config/refinement --config-name  electricity_nips-linear.yaml ckpt=/nethome/zchen959/great-explosion-murder-god-dynamight/diffbyol/diffbyol/m4_uncond_forecast/best_checkpoint.ckpt


#CUDA_VISIBLE_DEVICES=7 python train_model.py --config-path config/uncond --config-name train_electricity.yaml  wandb.name="electricity_ud0"  pretrain_epochs=400 max_epochs=400 

#CUDA_VISIBLE_DEVICES=2 python train_model.py --config-path config/uncond --config-name train_kdd_cup.yaml   wandb.name="kddcup_ud911" pretrain_epochs=400 max_epochs=300 sampler=ddpm num_samples=30


# python train_model.py --config-path config/uncond --config-name train_kdd_cup.yaml   wandb.name="kddcup_ud3" pretrain_epochs=400 load_pretrain_epochs=400 max_epochs=420 num_samples=100 #sampler_params.scale=80

# Set CUDA device

# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#   CUDA_VISIBLE_DEVICES=7 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_ud0_pred${pred_length}" \
#     pretrain_epochs=400 \
#     max_epochs=400 \
#     load_pretrain_epochs=400 \
#     num_samples=20 \
#     prediction_length=${pred_length}
# done

# for load_epochs in 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900; do
#      echo "Running with load_epochs=${load_epochs}"
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=3 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_traffic.yaml \
#     wandb.name="traffic_ud5_pred${pred_length}" \
#     pretrain_epochs=400 \
#     max_epochs=2000 \
#     load_pretrain_epochs=400 \
#     num_samples=25 \
#     prediction_length=${pred_length}
# done
#done
    #CUDA_VISIBLE_DEVICES=7 python train_model.py \
    #CUDA_VISIBLE_DEVICES=7 python run.py \

# Run the train_rl_model.py script with the desired command line arguments
# CUDA_VISIBLE_DEVICES=7 python train_rl_model.py \
#     --config-path config/cond \
#     --config-name traffic_nips.yaml \
#     wandb.name="traffic_rl0" \
#     pretrain_epochs=400 \
#     load_pretrain_epochs=400 \
#     max_epochs=420 \
#     num_samples=100 \
    # Optionally, uncomment and adjust the next line if you want to use sampler_params.scale
    # sampler_params.scale=80


  



#for load_epochs in 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#      echo "Running with load_epochs=${load_epochs}"
# for pred_length in 336; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=7 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_ETTh1.yaml \
#     wandb.name="ETTh1_ud1_pred${pred_length}_test" \
#     pretrain_epochs=400 \
#     max_epochs=1000 \
#     load_pretrain_epochs=400 \
#     num_samples=100 \
#     prediction_length=${pred_length}
# done
#done
#    sampler="auto_ddpm"


# for pred_length in 336; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=7 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_ETTh1.yaml \
#     wandb.name="ETTh1_ud2_pred${pred_length}_test" \
#     pretrain_epochs=1000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=1000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode="tranditional"
# done


# for load_epochs in  400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#         echo "Running with load_epochs=${load_epochs}"
# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=7 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_weather.yaml \
#     wandb.name="weather_feat0_lags0_0_pred${pred_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length}
# done
#done

# for pred_length in 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=7 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_ud1_pred${pred_length}" \
#     pretrain_epochs=900 \
#     max_epochs=1000 \
#     load_pretrain_epochs=900 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     use_lags=True \
#     use_features=True \
#     diffusion_mode="tranditional"
# done


cont_length=96


for pred_length in 96; do
  echo "Running with prediction_length=${pred_length}"
    CUDA_VISIBLE_DEVICES=7 python train_model.py \
    --config-path config/uncond \
    --config-name train_ETTm2.yaml \
    wandb.name="ETTm2_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
    pretrain_epochs=3000 \
    max_epochs=2000 \
    load_pretrain_epochs=3000 \
    num_samples=100 \
    prediction_length=${pred_length} \
    diffusion_mode="traditional" \
    use_lags=False \
    use_features=False \
    context_length=${cont_length}

for load_epochs in $(seq 50 50 3000); do
    echo "Running with prediction_length=${pred_length}"
        CUDA_VISIBLE_DEVICES=7 python run.py \
        --config-path config/uncond \
        --config-name train_ETTm2.yaml \
        wandb.name="ETTm2_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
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