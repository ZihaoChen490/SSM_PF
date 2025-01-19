

import matplotlib.pyplot as plt
import wandb
import torch
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from torchvision.utils import save_image
import wandb

# Context FID calculation helper
from pytorch_fid.fid_score import calculate_fid_given_paths
import json
import numpy as np
from scipy.stats import norm
import pandas as pd


def compute_crps(forecast_samples, observed):
    """
    Compute CRPS for a single time series.

    Args:
        forecast_samples (np.ndarray): Samples from the forecast distribution. Shape: (num_samples, prediction_length)
        observed (np.ndarray): Observed values. Shape: (prediction_length,)

    Returns:
        float: Average CRPS over the prediction length.
    """
    num_samples, prediction_length = forecast_samples.shape
    crps_list = []
    for t in range(prediction_length):
        forecast_cdf = np.sort(forecast_samples[:, t])  # Empirical CDF
        observed_indicator = forecast_cdf >= observed[t]
        crps = np.mean((forecast_cdf - observed_indicator)**2)
        crps_list.append(crps)
    return np.mean(crps_list)



def compute_lps(forecast_samples, observed):
    """
    Compute LPS for a single time series.

    Args:
        forecast_samples (np.ndarray): Samples from the forecast distribution. Shape: (num_samples, prediction_length)
        observed (np.ndarray): Observed values. Shape: (prediction_length,)

    Returns:
        float: Average LPS over the prediction length.
    """
    mean_forecast = np.mean(forecast_samples, axis=0)  # Shape: (prediction_length,)
    std_forecast = np.std(forecast_samples, axis=0)  # Shape: (prediction_length,)
    lps_list = -norm.logpdf(observed, loc=mean_forecast, scale=std_forecast)
    return np.mean(lps_list)

def evaluate_autoencoder(
    model,
    data_loader,
    save_dir="./evaluation_results",
    wandb_logger=None,
    num_examples=5,
    channels_to_plot=3,
):
    from pytorch_fid.fid_score import calculate_fid_given_paths  # Ensure you've installed pytorch-fid

    device = next(model.encoder.parameters()).device
    model.eval()
    real_series_dir = os.path.join(save_dir, "real_samples")
    generated_series_dir = os.path.join(save_dir, "generated_samples")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(real_series_dir, exist_ok=True)
    os.makedirs(generated_series_dir, exist_ok=True)

    total_loss = 0.0
    total_samples = 0
    examples_saved = 0

    # Metrics to compute
    correlation_scores = []
    discriminator_scores = []
    predictive_scores = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            x, _, features = model._extract_features(batch)
            if features is not None:
                features = features.to(device)

            # Set t=0 for pretraining (no noise)
            t = torch.zeros(x.shape[0], device=device, dtype=torch.long)

            # Encode and Decode
            latent, mu, log_var = model.encoder(x, t, features)
            recon = model.decoder(latent, features)

            # Compute MSE
            loss = F.mse_loss(recon, x, reduction="sum").item()
            total_loss += loss
            total_samples += x.numel()

            # Save real and generated time series for analysis
            for i in range(x.size(0)):
                # Save time series as CSV (for time series analysis)
                real_series_path = os.path.join(
                    real_series_dir, f"real_{batch_idx}_{i}.csv"
                )
                generated_series_path = os.path.join(
                    generated_series_dir, f"generated_{batch_idx}_{i}.csv"
                )

                pd.DataFrame(x[i].cpu().numpy()).to_csv(
                    real_series_path, index=False, header=False
                )
                pd.DataFrame(recon[i].cpu().numpy()).to_csv(
                    generated_series_path, index=False, header=False
                )

                # Optionally, save time series as plots
                if examples_saved < num_examples:
                    plt.figure()
                    for ch in range(min(channels_to_plot, x.size(1))):
                        plt.plot(x[i, ch].cpu().numpy(), label=f"Real Channel {ch}")
                        plt.plot(
                            recon[i, ch].cpu().numpy(),
                            label=f"Generated Channel {ch}",
                            linestyle="dashed",
                        )
                    plt.legend()
                    plt.title(f"Time Series Comparison (Sample {batch_idx}_{i})")
                    plt.savefig(
                        os.path.join(save_dir, f"comparison_{batch_idx}_{i}.png")
                    )
                    plt.close()
                    examples_saved += 1

            # Compute Correlational Score
            for i in range(x.size(0)):
                corr_real, _ = pearsonr(
                    x[i].cpu().numpy().flatten(),
                    recon[i].cpu().numpy().flatten(),
                )
                correlation_scores.append(corr_real)

            # Discriminator Scores (if available)
            if hasattr(model, "discriminator"):
                real_preds = model.discriminator(x, t)
                fake_preds = model.discriminator(recon.detach(), t)
                disc_score = (
                    -torch.mean(torch.log(real_preds) + torch.log(1.0 - fake_preds)).item()
                )
                discriminator_scores.append(disc_score)

            # Predictive Score (if predictor available)
            if hasattr(model, "predictor"):
                pred_real = model.predictor(x)
                pred_fake = model.predictor(recon)
                pred_score = mean_squared_error(
                    pred_real.cpu().numpy(), pred_fake.cpu().numpy()
                )
                predictive_scores.append(pred_score)

            # Save Reconstructions
            if examples_saved < num_examples:
                for i in range(x.size(0)):
                    if examples_saved >= num_examples:
                        break

                    original = x[i].cpu().numpy()
                    reconstructed = recon[i].cpu().numpy()

                    plt.figure(figsize=(10, 4))
                    for channel in range(min(channels_to_plot, original.shape[1])):
                        plt.plot(
                            original[:, channel],
                            label=f"Original Channel {channel+1}",
                        )
                        plt.plot(
                            reconstructed[:, channel],
                            linestyle="--",
                            label=f"Reconstructed Channel {channel+1}",
                        )

                    plt.legend()
                    plt.title(f"Reconstruction Example {examples_saved + 1}")
                    plt.xlabel("Time Steps")
                    plt.ylabel("Value")

                    plot_path = os.path.join(
                        save_dir, f"reconstruction_{examples_saved + 1}.png"
                    )
                    plt.savefig(plot_path)
                    plt.close()

                    if wandb_logger is not None:
                        wandb_logger.experiment.log(
                            {
                                f"Reconstruction {examples_saved + 1}": wandb.Image(
                                    plot_path
                                )
                            }
                        )

                    examples_saved += 1

    # Compute Final Metrics
    mse = total_loss / total_samples

    # 1) FID Score Calculation (note this is for images, so we are using CSV
    #    directories, which won't work by default for `calculate_fid_given_paths`.
    #    If you truly want FID for time series, see instructions below for adapting
    #    a time-series feature extractor.
    fid_score = None
    try:
        # Adapt the next line if you have actual image data or have converted
        # your time series to images. For CSV-based data, you'll need a custom pipeline.
        fid_score = calculate_fid_given_paths(
            [real_series_dir, generated_series_dir],
            batch_size=50,
            device=device.type,
            dims=2048,
            num_workers=4,
        )
    except Exception as e:
        print("Error computing FID (likely due to non-image data):", e)

    avg_corr = np.mean(correlation_scores)
    avg_disc = np.mean(discriminator_scores) if discriminator_scores else None
    avg_pred = np.mean(predictive_scores) if predictive_scores else None

    metrics = {
        "MSE": mse,
        "FID": fid_score,
        "Correlational Score": avg_corr,
        "Discriminative Score": avg_disc,
        "Predictive Score": avg_pred,
    }

    # Save Metrics
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Metrics saved to {metrics_path}")
    return metrics
