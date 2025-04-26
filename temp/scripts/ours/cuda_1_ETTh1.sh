export CUDA_VISIBLE_DEVICES=2


pred_length=192
cont_length=96
# Autoformer‐style pipeline
    CUDA_VISIBLE_DEVICES=1 python run.py \
    --config-path configs/uncond \
    --config-name train_ETTh1.yaml \
    wandb.name="ETTh1_feat0_lags0_4_pred${pred_length}_context${cont_length}" \
    loader=auto_ts_lib \
             root_path=./temp/datasets/ETT-small \
             data_path=ETTh1.csv \
             pred_len=96  \
             do_pretrain=true \
            pretrain_epochs=800 \
            max_epochs=200 \
        load_pretrain_epochs=800 \
        num_samples=100 \
    prediction_length=${pred_length} \
    diffusion_mode="traditional" \
    use_lags=False \
    use_features=False \
    context_length=${cont_length} \
    do_pretrain=True