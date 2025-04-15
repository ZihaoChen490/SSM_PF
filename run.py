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
            future_target = batch["future_target"].unsqueeze(-1).clone()
           
            # print('future_target.shape', future_target.shape)
            # print('batch["future_target"]', batch["future_target"].shape)
            # print('batch["past_target"]', batch["past_target"].shape)
            # print('batch["past_observed_values"]', batch["past_observed_values"].shape)
            # print('batch["future_observed_values"]', batch["future_observed_values"].shape)
            #batch["future_target"] = torch.zeros(past_target.shape[0], model.prediction_length, device=device)
            #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
            batch = to_device(batch, device)

            print('batch["future_target"]', batch["future_target"].shape)
            #batch["future_time_feat"] = None
            batch_y, scale_params, features = model._extract_features(batch)
            print('batch_y.shape',batch_y.shape)
            #print(features["past_observed_values"].shape)
            batch_y = batch_y.to(device)
            true = batch_y[:, -model.prediction_length:, :].detach().cpu().numpy()
            batch_y[:, -model.prediction_length:, :] = 0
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
                print('gt.shape',gt.shape)
                print('pd_series.shape',pd_series.shape)
                plot_batch_and_reconstruction(batch_y, x_recon, i,sample_idx=sample_idx, channel=0, save_dir=folder_path)
                #pd_series = x_recon[0, :, -1]
                visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
    preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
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




if __name__ == '__main__':
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    main()




