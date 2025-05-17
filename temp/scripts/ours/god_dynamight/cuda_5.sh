# for pred_length in 720 336 192 96; do
#   echo "Running with prediction_length=${pred_length}"
#   CUDA_VISIBLE_DEVICES=5 python run.py \
#     --config-path config/uncond \
#     --config-name train_uber_tlc.yaml \
#     wandb.name="uber_tlc_ud0_pred${pred_length}" \
#     pretrain_epochs=400 \
#     max_epochs=400 \
#     load_pretrain_epochs=400 \
#     num_samples=20 \
#     prediction_length=${pred_length}
# done

#for load_epochs in 200 250 300 350 400 450 500 600 700 800 900 1000; do
# for pred_length in 720; do
#     echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python train_model.py \
#       --config-path config/uncond \
#       --config-name train_traffic.yaml \
#       wandb.name="traffic_ud2_pred${pred_length}" \
#       pretrain_epochs=2000 \
#       max_epochs=2000 \
#       load_pretrain_epochs=1000 \
#       num_samples=50 \
#       prediction_length=${pred_length}
#   done
#done

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#     echo "Running with load_epochs=${load_epochs}"
# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python train_model.py \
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

# for load_epochs in 300 400 500 600 700 800 900 1000; do
#     echo "Running with load_epochs=${load_epochs}"
#     for pred_length in 720 336 192 96; do
#     echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python run.py \
#         --config-path config/uncond \
#         --config-name train_traffic.yaml \
#         wandb.name="traffic_ud0_pred${pred_length}" \
#         pretrain_epochs=1000 \
#         max_epochs=1000 \
#         load_pretrain_epochs=${load_epochs} \
#         num_samples=20 \
#         prediction_length=${pred_length}
#     done
# done


# cont_length=96

# for pred_length in 96 192; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_ETTh2.yaml \
#     wandb.name="ETTh2_feat0_lags0_0_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} 

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#     CUDA_VISIBLE_DEVICES=6 python run.py \
#     --config-path config/uncond \
#     --config-name train_ETTh2.yaml \
#     wandb.name="ETTh2_feat0_lags0_0_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length} \
#     do_pretrain=True
#     done

# done



# cont_length=96

# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python train_model.py \
#     --config-path config/uncond \
#     --config-name train_uber_tlc.yaml \
#     wandb.name="uber_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=false \
#     use_features=false \
#     context_length=${cont_length} 

# for load_epochs in 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000; do
#     CUDA_VISIBLE_DEVICES=6 python run.py \
#     --config-path config/uncond \
#     --config-name train_uber_tlc.yaml \
#     wandb.name="uber_feat0_lags0_1_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=false \
#     use_features=false \
#     context_length=${cont_length} \
#     do_pretrain=True
#     done

# done



# cont_length=96


# for pred_length in 336; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python run.py \
#     --config-path configs/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=800 \
#     max_epochs=3000 \
#     load_pretrain_epochs=2000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=false \
#     use_lags=false \
#     do_pretrain=true \
#     joint_finetune_mode=true

# cont_length=96

# for pred_length in 720; do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python run.py \
#     --config-path configs/uncond \
#     --config-name train_ETTh1.yaml \
#     wandb.name="ETTh1_feat0_lags0_2_pred${pred_length}_context${cont_length}" \
#     loader=auto_ts_lib \
#     root_path=./temp/datasets/ETT-small \
#     data_path=ETTh1.csv \
#     pred_len=${pred_length}  \
#     pretrain_epochs=2000 \
#     max_epochs=100 \
#     load_pretrain_epochs=4000 \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     diffusion_mode=autoregressive \
#     use_lags=False \
#     use_features=False \
#     context_length=${cont_length}

# for load_epochs in $(seq 800 100 1000); do
#   echo "Running with prediction_length=${pred_length}"
#     CUDA_VISIBLE_DEVICES=5 python run.py \
#     --config-path config/uncond \
#     --config-name train_electricity.yaml \
#     wandb.name="electricity_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
#     pretrain_epochs=2000 \
#     max_epochs=1000 \
#     load_pretrain_epochs=${load_epochs} \
#     num_samples=100 \
#     prediction_length=${pred_length} \
#     context_length=${cont_length} \
#     use_features=false \
#     use_lags=false \
#     do_pretrain=true
# done
done