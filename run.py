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
from src.utils.plot_utils import plot_batch_and_reconstruction

import importlib
import pandas as pd
from src.evaluation.exp_long_term_forecasting import Exp_Long_Term_Forecast
from torch.utils.data import DataLoader
torch.set_default_dtype(torch.float32)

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


import matplotlib.pyplot as plt
import torch
import numpy as np

def visualize_extract_features(model, data_sample, sample_idx=0, save_dir=None):
    """
    Extracts features using model._extract_features and then plots:
      - The main input x over time (which will include additional channels if lags are enabled).
      - The auxiliary features (if use_features=True).
    
    Args:
        model: The model object with _extract_features, and flags use_features and use_lags.
        data_sample (dict): A data dictionary (one sample or a mini-batch).
        sample_idx (int): Which sample in the batch to visualize.
        save_dir (str or None): Directory to save the generated plots. If None, plots are shown interactively.
    """
    # Get features from the model.
    x, scale, features = model._extract_features(data_sample)
    
    # Assume x has shape [B, T, C]. We'll extract sample sample_idx.
    if torch.is_tensor(x):
        x_np = x[sample_idx].detach().cpu().numpy()
    else:
        x_np = np.array(x)[sample_idx]
    
    T, C = x_np.shape
    fig, ax = plt.subplots(figsize=(10, 4))
    for c in range(C):
        ax.plot(np.arange(T), x_np[:, c], label=f"channel {c}")
    ax.set_title("Input x (including lag channels if enabled)")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.legend()
    plt.tight_layout()
    
    # Save or show the input x figure.
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"input_x_feat{model.use_features}_lags{model.use_lags}_sample_{sample_idx}.png")
        plt.savefig(save_path)
        print(f"Saved input x plot to: {save_path}")
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)

    # If additional features are enabled, plot them.
    if features is not None:
        # Features shape is assumed to be [B, T, D]
        if torch.is_tensor(features):
            feat_np = features[sample_idx].detach().cpu().numpy()
        else:
            feat_np = np.array(features)[sample_idx]
            
        T_feat, D = feat_np.shape
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        for d in range(D):
            ax2.plot(np.arange(T_feat), feat_np[:, d], label=f"feature {d}")
        ax2.set_title("Auxiliary features (e.g. static/time features)")
        ax2.set_xlabel("Time step")
        ax2.set_ylabel("Value")
        ax2.legend()
        plt.tight_layout()
        
        # Save or show auxiliary features figure.
        if save_dir is not None:
            save_path2 = os.path.join(save_dir, f"aux_features_feat{model.use_features}_lags{model.use_lags}_sample_{sample_idx}.png")
            plt.savefig(save_path2)
            print(f"Saved auxiliary features plot to: {save_path2}")
            plt.close(fig2)
        else:
            plt.show()
            plt.close(fig2)
    else:
        print("No auxiliary features used (use_features is False).")



def create_dummy_data(B=1, T=288, C=1, context_length=96, prediction_length=192):
    """
    Create a dummy data sample with fields expected by _extract_features.
    The dummy data mimics a single time series with past and future parts.
    """
    # In a forecasting setup, we'll assume that the full target is of length T.
    # We let the first (T - prediction_length) be the observed past, and the remaining be the future.
    past_target = torch.rand(B, T - prediction_length, C)
    future_target = torch.rand(B, prediction_length, C)
    past_observed_values = torch.ones(B, T - prediction_length)
    future_observed_values = torch.ones(B, prediction_length)
    # Dummy time features: here we assume past_time_feat is size [B, context_length, 5]
    past_time_feat = torch.rand(B, context_length, 5)
    future_time_feat = torch.rand(B, prediction_length, 5)
    # Dummy statistics for scaling.
    stats = torch.ones(B, 1)
    # For static features (if any).
    feat_static_cat = torch.zeros(B, 1, dtype=torch.int)
    feat_static_real = torch.ones(B, 1)
    
    # For time: we'll use NumPy datetime objects.
    start = [np.datetime64('2008-06-16T17:00') for _ in range(B)]
    # Item ids, unique per series.
    item_id = [f"item_{i}" for i in range(B)]
    
    # Construct the full data dictionary.
    data = {
        "past_target": torch.cat([past_target, future_target], dim=1),  # full target, shape [B, T, C]
        "past_observed_values": torch.cat([past_observed_values, future_observed_values], dim=1),
        "future_target": future_target,  # ground truth for future, shape [B, prediction_length, C]
        "past_time_feat": past_time_feat,
        "future_time_feat": future_time_feat,
        "stats": stats,
        "feat_static_cat": feat_static_cat,
        "feat_static_real": feat_static_real,
        "start": start,
        "item_id": item_id,
    }
    return data





def prepare_test_dataloader(config, is_train=False):
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(config)
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    model.to(device)

    save_dir = Path.cwd() / 'temp' / config.log_dir / config.wandb.project / config.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    test_dataset = dataset.test

    print('model.lags_seq',model.lags_seq)
    print('past_length',config["context_length"] + max(model.lags_seq))
    print('future_length',config["prediction_length"])
    test_splitter = create_splitter(
        past_length=config["context_length"] + max(model.lags_seq),
        future_length=config["prediction_length"],
        mode="val",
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

def prepare_gluonts(cfg):
    """
    Build your GluonTS‐based model, data‐loaders, device and save_dir
    from the Hydra cfg, using your existing load_model / load_datasets.
    """
    # 1) Instantiate the model and find the torch device
    model, device = load_model(cfg)

    # 2) Build the train and test DataLoaders
    #    load_datasets returns (train_loader, test_loader, transformed_data, transformation, training_data, dataset)
    train_loader, test_loader, *_ = load_datasets(cfg)

    # 3) Make sure the model has a save_dir set, and actually create it
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir  # in case downstream code expects this

    return train_loader, test_loader, model, device, save_dir


def test_pretrain_model(config, model, test_loader, device, save_dir, test=True):
    folder_path = os.path.join(save_dir,'./test_results/')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
    config_dict = OmegaConf.to_container(config, resolve=True)
    preds = []
    trues = []
    ############### test ##################
    model.eval()
    # Assuming 'model' is already instantiated; you can test various settings
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            past_target = batch["past_target"]
            future_target = batch["future_target"].unsqueeze(-1).clone()
               # For instance, iterate through different settings:
            batch = to_device(batch, device)
            # print('future_target.shape', future_target.shape)
            # print('batch["future_target"]', batch["future_target"].shape)
            # print('batch["past_target"]', batch["past_target"].shape)
            # print('batch["past_observed_values"]', batch["past_observed_values"].shape)
            # print('batch["future_observed_values"]', batch["future_observed_values"].shape)
            #batch["future_target"] = torch.zeros(past_target.shape[0], model.prediction_length, device=device)
            #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
            #batch["future_time_feat"] = None
            batch_y, scale_params, features = model._extract_features(batch)
            batch_y_np = batch_y.detach().cpu().numpy()  # shape [B, context+future, C]
            #print(features["past_observed_values"].shape)
            #print('scale_prarams',scale_params,scale_params.shape)
            #print('batch_y.shape',batch_y.shape)
            batch_y = batch_y.to(device)
            scale_params=scale_params.detach().cpu().numpy()
            true = batch_y[:, -model.prediction_length:, :].detach().cpu().numpy()
            batch_y[:, -model.prediction_length:, :] = torch.randn(batch_y[:, -model.prediction_length:, :].shape).to(device)
            t = torch.randint(0, model.timesteps, (batch_y.shape[0],), device=device).long()
            z_start, pi, mu, log_var, comp_idx = model.encoder(batch_y, t=t, features=features)            
            x_recon = model.decoder(z_start, features)
            outputs = x_recon[:, -model.prediction_length:, :]
            outputs = outputs.detach().cpu().numpy()
            preds.append(outputs)
            trues.append(true)

            
            if i % 20 == 0:
                sample_idx=0
                inp = batch_y[:,:model.context_length,:].detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                batch_y[:, -model.prediction_length:, 0:] = true#.to(model.device)

                x_recon = x_recon.detach().cpu().numpy()
                gt = np.concatenate((inp[sample_idx, :, -1], true[sample_idx, :, -1]), axis=0)
                pd_series = np.concatenate((inp[sample_idx, :, -1], outputs[sample_idx, :, -1]), axis=0)
                #print('gt.shape',gt.shape)
                #print('pd_series.shape',pd_series.shape)
                plot_batch_and_reconstruction(batch_y, x_recon, i,sample_idx=sample_idx, channel=0, save_dir=folder_path)
                #pd_series = x_recon[0, :, -1]
                visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
            # 5) compute per‐sample MSE for this batch
            mse_batch = np.mean((outputs - true) ** 2, axis=(1, 2))   # shape -> (B,)

            # 6) visualize any “bad” samples
            for j, mse_val in enumerate(mse_batch):
                if mse_val > 100.0:
                    inp_ctx = batch_y_np[j, :model.context_length, 0]
                    gt      = np.concatenate([inp_ctx, true[j, :, 0]], axis=0)
                    pd      = np.concatenate([inp_ctx, outputs[j, :, 0]], axis=0)

                    print(f"[Batch {i}, Sample {j}] High MSE={mse_val:.2f}, plotting …")
                    plot_batch_and_reconstruction(
                        batch_y,
                        x_recon,
                        idx=i,
                        sample_idx=j,
                        channel=0,
                        save_dir=folder_path,
                    )
                    visual(gt, pd, os.path.join(folder_path, f"bad_b{i}_s{j}.pdf"))
    preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    mse_batch = np.mean((outputs - true) ** 2, axis=(1, 2))
    for sample_idx, this_mse in enumerate(mse_batch):
        if this_mse > 100:
            visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
    print('preds.shape',preds.shape)
    print('trues.shape',trues.shape)
    # Ensure correct shape
    assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
    true_values = trues[0, :, -1]
    predicted_values = preds[0, :, -1]
    plot_performance(true_values, predicted_values, save_dir)
    preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
    trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
    
    
    
    print('preds.shape',preds.shape,trues.shape)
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



            # for key, value in batch.items():
            #     print(f"Key: {key}, value: {value}")
            # batch_sample = {}
            # for key, value in batch.items():
            #     if torch.is_tensor(value):
            #         # Convert the entire tensor to a NumPy array.
            #         batch_sample[key] = value.detach().cpu().numpy()
            #     else:
            #         batch_sample[key] = value



            # full_series_list = []
            # # Now, for example, item_id may be an array or list of IDs.
            # item_ids = batch_sample.get("item_id", None)
            # if item_ids is None:
            #     # If there's no item_id field, use a default for each sample.
            #     num_samples = batch_sample["past_target"].shape[0]
            #     item_ids = [f"item_{i}" for i in range(num_samples)]
            # for item_idx in item_ids:
            #     past_idx_dict = batch_sample.get("past_indices")
            #     future_idx_dict = batch_sample.get("future_indices")
            #     if past_idx_dict is None or future_idx_dict is None:
            #         print("Index fields are missing!")
            #         return
            #     full_series = model.full_series_dict_test.get(item_idx)
            #     full_series_list.append(full_series)
            # # To be safe, we assume they're lists of dictionaries.
            # past_indices_list = batch["past_indices"]  # e.g., [{'start': ..., 'end': ...}, ...]
            # future_indices_list = batch["future_indices"]
            # print('past_indices_list',past_indices_list)
            # print('future_indices_list',future_indices_list)
            # print('full_series_list',len(full_series_list), full_series_list[0].shape)
            # # Build a list of true future sequences for the batch:
            # true_futures = []
            # for j in range(len(item_ids)):
            #     if full_series_list[j] is None:
            #         true_futures.append(None)
            #     else:
            #         ps = past_indices_list[j]
            #         fs = future_indices_list[j]
            #         # Here, we assume that the future indices refer to positions in the full series.
            #         start_idx = ps["end"] + 1  # For example, if past_indices end at the last observed index.
            #         end_idx = fs["end"]        # Depending on how you define slicing, adjust accordingly.
            #         true_future = np.expand_dims(full_series_list[j][start_idx : end_idx + 1], axis=-1)
            #         true_futures.append(true_future)
            
            # # Print out the shape or a summary of each true future sequence:
            # for j, seq in enumerate(true_futures):
            #     if seq is not None:
            #         print(f"Sample {j}: True future sequence length: {len(seq)}")
            #     else:
            #         print(f"Sample {j}: True future sequence not found.")
            #true_futures = np.stack(true_futures, axis=0)
            # raise ValueError
            # print('batch["future_time_feat"]', batch["future_time_feat"].shape)
            # print('batch["past_observed_values"]', batch["past_observed_values"].shape)
            # print('batch["past_time_feat"]', batch["past_time_feat"].shape)
            # print('batch["past_target"]', batch["past_target"].shape)
            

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
            true = batch_y[:, -model.prediction_length:, :].detach().cpu().numpy()
            batch_y[:, -model.prediction_length:, :] = 0
            t = torch.randint(0, model.timesteps, (batch_y.shape[0],), device=device).long()
            z_start, pi, mu, log_var, comp_idx = model.encoder(batch_y, t=t, features=features)            
            if model.diffusion_mode == "tradition":
                outputs = og(past_target = batch["past_target"], past_observed_values = batch["past_observed_values"], feat_static_cat = batch["feat_static_cat"], 
                            feat_static_real= batch["feat_static_real"], 
                            past_time_feat = batch["past_time_feat"],
                            future_time_feat = batch["future_time_feat"])
                x_recon = model.decoder(z_start, features)
                outputs = x_recon[:, -model.prediction_length:, :]
                outputs = outputs.detach().cpu().numpy()
                preds.append(outputs)
                trues.append(batch_y_slice)
            elif model.diffusion_mode == "autoregressive":
                
                
                outputs = outputs.detach().cpu().numpy()
            preds.append(outputs)
            trues.append(true)
            
            #print(features["past_observed_values"].shape)
            
            batch_y_slice = batch_y[:, -prediction_length:, :].to(model.device)
            
            #x_recon = x_recon.detach().cpu().numpy()
            batch_y_slice = batch_y_slice.detach().cpu().numpy()
            # print('outputs.shape',outputs.shape)
            # print('batch_y_slice.shape',batch_y_slice.shape)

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
    print("Mean absolute error:", np.mean(np.abs(errors)))
    print("Mean squared error:", np.mean(errors**2))
    print("Max error:", np.max(np.abs(errors)))
    print("Error quantiles:", np.percentile(np.abs(errors), [50, 75, 90, 95, 99]))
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
    plt.savefig(os.path.join(save_dir, './test_results/performance.png'))
    plt.close()





def prepare_autots(cfg):
    """
    Turn the old argparse loader into exactly the same tuple
    (train_loader, test_loader, model, device, save_dir)
    that your GluonTS branch returns.
    """
    # 1) spin up the old Exp class
    Exp = Exp_Long_Term_Forecast  # or dispatch on auto_cfg.task_name
    exp = Exp(cfg)           # this will read auto_cfg.root_path, data_path, etc.

    # 2) it will create its own internal train/test loaders
    setting = cfg.model_id
    # training
    if cfg.is_training:
        exp.train(setting)
    # testing
    exp.test(setting)

    # 3) now we need to grab the loaders back out of `exp`.  
    #    You'll have to inspect Exp_Long_Term_Forecast to see where it kept them.
    #    Let's assume it stored them as exp.train_loader and exp.test_loader:
    train_loader = exp.train_loader
    test_loader  = exp.test_loader

    # 4) grab the model & device & a save_dir just like you're doing in the GluonTS branch
    model   = exp.model
    device  = exp.device
    save_dir = Path(exp.save_dir)  # wherever that exp put its outputs

    return train_loader, test_loader, model, device, save_dir


@hydra.main(version_base="1.3", config_path="./configs", config_name=None)
def main(cfg: DictConfig):
    # first pick your loader
    if cfg.loader == "gluonts":
        train_loader, test_loader, model, device, save_dir = prepare_gluonts(cfg)
    elif cfg.loader == "auto_ts_lib":
        train_loader, test_loader, model, device, save_dir = prepare_autots(cfg)
    else:
        raise ValueError(f"Unknown loader: {cfg.loader}")

    # if cfg.do_pretrain:
    #     mse, mae = test_pretrain_model(cfg, model, test_loader, device, save_dir)
    # else:
    #     mse, mae = test_diffusion_model(cfg, model, test_loader, device, save_dir)

    return

if __name__ == '__main__':
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    main()




