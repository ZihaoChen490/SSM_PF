import argparse
import torch
import random
import numpy as np

from omegaconf import OmegaConf, DictConfig
import os
from src.utils import metric, create_splitter, MaskInput ,load_pretrained_model, load_diffusion_model
from src.utils.data_utils import prepare_dataset_and_transforms
import matplotlib.pyplot as plt
import hydra
from gluonts.dataset.field_names import FieldName
from gluonts.dataset.common import Cached
from gluonts.dataset.loader import InferenceDataLoader
from gluonts.torch.batchify import batchify
from pathlib import Path

from src.sampler import DDPMGuidance, DDIMGuidance, latentDDPMGuidance, latentDDIMGuidance, ConsistencyGuidance, latentDDPMAutoReGuidance
import copy
from tqdm import tqdm


@hydra.main(version_base="1.3", config_path="./configs", config_name=None)
def main(cfg: DictConfig):
    if cfg.do_pretrain:
        mse, mae = test_pretrain(cfg)
    else:
        mse, mae = test_diffusion(cfg)

def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    
    
def to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device)
    elif isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, (list, tuple)):
        return type(batch)(to_device(x, device) for x in batch)
    return batch






def prepare_test_dataloader(config, is_train=False):
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(config)
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    model.to(device)

    save_dir = Path.cwd() / config.log_dir / config.wandb.project / config.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    test_dataset = dataset.test

    print('model.lags_seq',model.lags_seq)
    print('past_length',config["context_length"] + max(model.lags_seq))
    print('future_length',config["prediction_length"])
    test_splitter = create_splitter(
        past_length=config["context_length"] + max(model.lags_seq),
        future_length=config["prediction_length"],
        mode="test",
    )
    missing_data_kwargs_list = [
            {
                "missing_scenario": "BM-E",
                "missing_values": config["prediction_length"],
            }
        ]
    missing_data_kwargs = missing_data_kwargs_list[0]
    masking_transform = MaskInput(
        FieldName.TARGET,
        FieldName.OBSERVED_VALUES,
        config["context_length"],
        missing_data_kwargs["missing_scenario"],
        missing_data_kwargs["missing_values"],
    )
    test_transform = test_splitter #+ masking_transform
    transformed_testdata = transformation.apply(
        test_dataset, is_train=False
    )    
    test_loader = InferenceDataLoader(
        Cached(transformed_testdata),
        batch_size=config.batch_size,
        transform=test_transform,
        stack_fn=batchify,  )
    

    return test_loader, model, device, save_dir


def test_pretrain(config, test=True):
    test_loader, model, device, save_dir=prepare_test_dataloader(config, test)

    load_pretrain_epochs = config.get("load_pretrain_epochs", 1000)
    if test:
        pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(load_pretrain_epochs)-1)}.ckpt"    
        model=load_pretrained_model(model, pretrain_ckpt_path, device)
    test_mse, test_mae = test_pretrain_model(config, model, test_loader, device, save_dir, test)
    return test_mse, test_mae


def test_diffusion(config, test=True):
    test_loader, model, device, save_dir=prepare_test_dataloader(config, test)

    load_pretrain_epochs = config.get("load_pretrain_epochs", 1000)
    if test:
        pretrain_ckpt_path = save_dir / f"diff_{model.diffusion_mode}_epoch_{str(int(load_pretrain_epochs)-1)}.ckpt"    
        model= load_diffusion_model(model, pretrain_ckpt_path, device)
    test_mse, test_mae = test_diffusion_model(config, model, test_loader, device, save_dir, test)
    return test_mse, test_mae




def test_pretrain_model(config, model, test_loader, device, save_dir, test=True):
    folder_path = os.path.join(save_dir,'./test_results/')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
    config_dict = OmegaConf.to_container(config, resolve=True)
    preds = []
    trues = []
    ############### test ##################
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            past_target = batch["past_target"]
            batch["future_target"] = torch.zeros(past_target.shape[0], model.prediction_length, device=device)
            #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
            batch = to_device(batch, device)
            # for key, value in batch.items():
            #     print(f"Key: {key}, value: {value.shape}")
            # raise ValueError
            # print('batch["future_time_feat"]', batch["future_time_feat"].shape)
            # print('batch["past_observed_values"]', batch["past_observed_values"].shape)
            # print('batch["past_time_feat"]', batch["past_time_feat"].shape)
            # print('batch["past_target"]', batch["past_target"].shape)
            # print('batch["future_target"]', batch["future_target"].shape)
             #batch["future_time_feat"] = None
            batch_y, _, features = model._extract_features(batch)
            batch_y = batch_y.to(device)
            t = torch.randint(0, model.timesteps, (batch_y.shape[0],), device=device).long()
            z_start, pi, mu, log_var, comp_idx = model.encoder(batch_y, t=t, features=features)            
            x_recon = model.decoder(z_start, features)
            outputs = x_recon[:, -model.prediction_length:, 0:]
            batch_y_slice = batch_y[:, -model.prediction_length:, 0:].to(model.device)
            outputs = outputs.detach().cpu().numpy()
            x_recon = x_recon.detach().cpu().numpy()
            batch_y_slice = batch_y_slice.detach().cpu().numpy()
            # print('outputs.shape',outputs.shape)
            # print('batch_y_slice.shape',batch_y_slice.shape)
            preds.append(outputs)
            trues.append(batch_y_slice)
            if i % 20 == 0:
                inp = batch_y.detach().cpu().numpy()
                gt = np.concatenate((inp[0, :, -1], batch_y_slice[0, :, -1]), axis=0)
                pd_series = np.concatenate((inp[0, :, -1], outputs[0, :, -1]), axis=0)
                #pd_series = x_recon[0, :, -1]
                visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
    preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    # print('preds.shape',preds.shape)
    # print('trues.shape',trues.shape)
    # Ensure correct shape
    assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
    true_values = trues[0, :, -1]
    predicted_values = preds[0, :, -1]
    plot_performance(true_values, predicted_values, save_dir)
    preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
    trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
    mae, mse, rmse, mape, mspe = metric(preds, trues)
    print(f"Test MSE: {mse}, Test MAE: {mae}")
    folder_result = os.path.join(save_dir, './results/')
    if not os.path.exists(folder_result):
        os.makedirs(folder_result)
    with open(f"{save_dir}/results/result_long_term_forecast.txt", "a") as f:
        f.write(str(config_dict) + "\n")  # Convert the dictionary to a string
        f.write(f"mse: {mse}, mae: {mae}\n\n")
    np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
    np.save(os.path.join(folder_result, 'pred.npy'), preds)
    np.save(os.path.join(folder_result, 'true.npy'), trues)
    return mse, mae





# def test_diffusion_model(config, model, test_loader, device, save_dir, test=True):
#     folder_path = os.path.join(save_dir,'./test_results/')
#     if not os.path.exists(folder_path):
#         os.makedirs(folder_path, exist_ok=True)
#     config_dict = OmegaConf.to_container(config, resolve=True)
#     preds = []
#     trues = []
#     ############### test ##################
#     model.eval()
#     with torch.no_grad():
#         for i, batch in enumerate(test_loader):
#             past_target = batch["past_target"]
#             batch["future_target"] = torch.zeros(past_target.shape[0], model.prediction_length, device=device)
#             #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
#             batch = to_device(batch, device)
#             batch_y, _, features = model._extract_features(batch)
#             batch_y = batch_y.to(device)
#             t = torch.randint(0, model.timesteps, (batch_y.shape[0],), device=device).long()
#             z_start, pi, mu, log_var, comp_idx = model.encoder(batch_y, t=t, features=features)            
#             x_recon = model.decoder(z_start, features)
#             outputs = x_recon[:, -model.prediction_length:, 0:]
#             batch_y_slice = batch_y[:, -model.prediction_length:, 0:].to(model.device)
#             outputs = outputs.detach().cpu().numpy()
#             x_recon = x_recon.detach().cpu().numpy()
#             batch_y_slice = batch_y_slice.detach().cpu().numpy()
#             # print('outputs.shape',outputs.shape)
#             # print('batch_y_slice.shape',batch_y_slice.shape)
#             preds.append(outputs)
#             trues.append(batch_y_slice)
#             if i % 20 == 0:
#                 inp = batch_y.detach().cpu().numpy()
#                 gt = np.concatenate((inp[0, :, -1], batch_y_slice[0, :, -1]), axis=0)
#                 pd_series = np.concatenate((inp[0, :, -1], outputs[0, :, -1]), axis=0)
#                 #pd_series = x_recon[0, :, -1]
#                 visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
#     preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#     trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#     # print('preds.shape',preds.shape)
#     # print('trues.shape',trues.shape)
#     # Ensure correct shape
#     assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
#     true_values = trues[0, :, -1]
#     predicted_values = preds[0, :, -1]
#     plot_performance(true_values, predicted_values, save_dir)
#     preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
#     trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
#     mae, mse, rmse, mape, mspe = metric(preds, trues)
#     print(f"Test MSE: {mse}, Test MAE: {mae}")
#     folder_result = os.path.join(save_dir, './results/')
#     if not os.path.exists(folder_result):
#         os.makedirs(folder_result)
#     with open(f"{save_dir}/results/diffusion_results.txt", "a") as f:
#         f.write(str(config_dict) + "\n")  # Convert the dictionary to a string
#         f.write(f"mse: {mse}, mae: {mae}\n\n")
#     np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
#     np.save(os.path.join(folder_result, 'pred.npy'), preds)
#     np.save(os.path.join(folder_result, 'true.npy'), trues)
#     return mse, mae


def test_diffusion_model(config, model, test_loader, device, save_dir, test=True):
    folder_path = os.path.join(save_dir,'./test_results/')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
    config_dict = OmegaConf.to_container(config, resolve=True)
    preds = []
    trues = []
    sampler = config["sampler"]
    if sampler == "ddpm":
        Guidance = latentDDPMGuidance
    elif sampler == "ddim":
        Guidance = latentDDIMGuidance
    elif sampler == "csm":
        Guidance = ConsistencyGuidance
    elif sampler == "auto_ddpm":
        Guidance = latentDDPMAutoReGuidance
    else:
        raise ValueError(f"Unknown sampler type: {sampler}")
    prediction_length = config["prediction_length"]
    og = Guidance(
                    model,
                    prediction_length,
                    num_samples=config["num_samples"],
                    **config["sampler_params"],
                )
    total_batches = len(test_loader)
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, total=total_batches, desc="Processing batches", leave=False)):
            past_target = batch["past_target"]
            batch["future_target"] = torch.zeros(past_target.shape[0], prediction_length, device=device)
            #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
            batch = to_device(batch, device)

            batch_y, _, features = model._extract_features(batch)

            #print(features["past_observed_values"].shape)
            outputs = og(past_target = batch["past_target"], past_observed_values = batch["past_observed_values"], feat_static_cat = batch["feat_static_cat"], 
                            feat_static_real= batch["feat_static_real"], 
                            past_time_feat = batch["past_time_feat"],
                            future_time_feat = batch["future_time_feat"])
            batch_y_slice = batch_y[:, -prediction_length:, :].to(model.device)
            outputs = outputs.detach().cpu().numpy()
            #x_recon = x_recon.detach().cpu().numpy()
            batch_y_slice = batch_y_slice.detach().cpu().numpy()
            # print('outputs.shape',outputs.shape)
            # print('batch_y_slice.shape',batch_y_slice.shape)
            preds.append(outputs)
            trues.append(batch_y_slice)
            if i % 20 == 0:
                inp = batch_y.detach().cpu().numpy()
                gt = np.concatenate((inp[0, :, -1], batch_y_slice[0, :, -1]), axis=0)
                pd_series = np.concatenate((inp[0, :, -1], outputs[0, :, -1]), axis=0)
                #pd_series = x_recon[0, :, -1]
                visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
    preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    # print('preds.shape',preds.shape)
    # print('trues.shape',trues.shape)
    # Ensure correct shape
    assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
    true_values = trues[0, :, -1]
    predicted_values = preds[0, :, -1]
    plot_performance(true_values, predicted_values, save_dir)
    preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
    trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
    mae, mse, rmse, mape, mspe = metric(preds, trues)
    print(f"Test MSE: {mse}, Test MAE: {mae}")
    folder_result = os.path.join(save_dir, './results/')
    if not os.path.exists(folder_result):
        os.makedirs(folder_result)
    with open(f"{save_dir}/results/diffusion_results.txt", "a") as f:
        f.write(str(config_dict) + "\n")  # Convert the dictionary to a string
        f.write(f"mse: {mse}, mae: {mae}, load epoch: {config['max_epochs']}\n\n")
    np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
    np.save(os.path.join(folder_result, 'pred.npy'), preds)
    np.save(os.path.join(folder_result, 'true.npy'), trues)
    return mse, mae

def plot_performance(true_values, predicted_values, save_dir):
    # Calculate errors
    errors = predicted_values - true_values
    squared_errors = errors ** 2
    absolute_errors = np.abs(errors)
    
    # Calculate MSE and MAE
    mse = np.mean(squared_errors)
    mae = np.mean(absolute_errors)
    
    # Create subplots for visualization
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    # Plot true vs predicted
    axs[0, 0].plot(true_values, label='True Values', color='blue', alpha=0.6)
    axs[0, 0].plot(predicted_values, label='Predicted Values', color='red', alpha=0.6)
    axs[0, 0].set_title('True vs Predicted')
    axs[0, 0].legend()

    # Plot error
    axs[0, 1].plot(errors, label='Prediction Errors', color='green')
    axs[0, 1].set_title('Prediction Errors')
    axs[0, 1].legend()

    # Plot squared errors for MSE
    axs[1, 0].plot(squared_errors, label='Squared Errors', color='orange')
    axs[1, 0].set_title(f'Squared Errors (MSE: {mse:.4f})')
    axs[1, 0].legend()

    # Plot absolute errors for MAE
    axs[1, 1].plot(absolute_errors, label='Absolute Errors', color='purple')
    axs[1, 1].set_title(f'Absolute Errors (MAE: {mae:.4f})')
    axs[1, 1].legend()

    # Display the plot
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'performance.png'))
    plt.close()




if __name__ == '__main__':
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    main()




