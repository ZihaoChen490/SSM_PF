import torch
import matplotlib.pyplot as plt
import wandb


def debug_plot(x, x_recon, batch_idx, recon_loss, sample_idx=0, wandb_log=True, max_channels=4):
    """
    x:        torch.Tensor, shape [B, T, C] or [B, T] 
    x_recon:  torch.Tensor, same shape as x
    batch_idx: int
    recon_loss: float (or tensor.item())
    sample_idx: which sample in the batch to plot
    wandb_log: bool, whether to log to W&B or just show/save the plot
    max_channels: max number of channels to plot
    """
    # 1) Convert to CPU numpy
    original = x[sample_idx].detach().cpu().numpy()
    reconstructed = x_recon[sample_idx].detach().cpu().numpy()

    # Ensure we handle shape [T] or [T, C]
    if original.ndim == 1:
        # There's only 1 channel
        original = original[:, None]       # shape [T, 1]
        reconstructed = reconstructed[:, None] 
    T, C = original.shape  # T = time, C = channels

    # If more channels than max_channels, truncate
    C_to_plot = min(C, max_channels)

    fig, axes = plt.subplots(C_to_plot, 1, figsize=(8, 2*C_to_plot), sharex=True)
    if C_to_plot == 1:
        axes = [axes]  # make it iterable

    for i in range(C_to_plot):
        ax = axes[i]
        ax.plot(original[:, i], label=f"Original (chan {i})", linestyle='-', color='blue')
        ax.plot(reconstructed[:, i], label=f"Reconstruction (chan {i})",
                linestyle=':', color='orange')  # dotted line style

        ax.legend()
        ax.set_title(f"Batch {batch_idx}, Sample {sample_idx}, channel={i}, loss={recon_loss:.4f}")

    plt.tight_layout()

    if wandb_log:
        # Log to wandb
        wandb.log({"spike_batch_samples": wandb.Image(fig)})
        plt.close(fig)  # close after logging to free resources
    else:
        # You could save or show locally
        plt.savefig(f"spike_batch{batch_idx}_sample{sample_idx}.png")
        plt.show()
        plt.close(fig)

def update_ema(target_state_dict, source_state_dict, rate=0.99):
    with torch.no_grad():
        for key, value in source_state_dict.items():
            ema_value = target_state_dict[key]
            ema_value.copy_(
                rate * ema_value + (1.0 - rate) * value.cpu(),
                non_blocking=True,
            )
from gluonts.torch.model.predictor import PyTorchPredictor

def safe_check(tensor, name="tensor"):
    if torch.isnan(tensor).any():
        raise ValueError(f"{name} has NaNs!")
    if torch.isinf(tensor).any():
        raise ValueError(f"{name} has Infs!")
    # Optionally, check extremely large values:
    if (torch.abs(tensor) > 1e22).any():
        raise ValueError(f"{name} has some >1e22 values. Potential explosion.")



def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(
            f"input has {x.ndim} dims but target_dims is {target_dims}, which is less"
        )
    return x[(...,) + (None,) * dims_to_append]

def mean_flat(tensor):
    """
    Take the mean over all non-batch dimensions.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))

def get_weightings(weight_schedule, snrs, sigma_data):
    if weight_schedule == "snr":
        weightings = snrs
    elif weight_schedule == "snr+1":
        weightings = snrs + 1
    elif weight_schedule == "karras":
        weightings = snrs + 1.0 / sigma_data**2
    elif weight_schedule == "truncated-snr":
        weightings = torch.clamp(snrs, min=1.0)
    elif weight_schedule == "uniform":
        weightings = torch.ones_like(snrs)
    else:
        raise NotImplementedError()
    return weightings

def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0, device="cpu"):
    """Constructs the noise schedule of Karras et al. (2022)."""
    ramp = torch.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return append_zero(sigmas).to(device)


def append_zero(x):
    return torch.cat([x, x.new_zeros([1])])

def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(
            f"input has {x.ndim} dims but target_dims is {target_dims}, which is less"
        )
    return x[(...,) + (None,) * dims_to_append]

def compute_change_weights(x, window=1, eps=1e-8):
    """
    Compute a weight mask based on local differences.
    A simple way is to compute the absolute difference between consecutive time steps
    and then normalize it to [0, 1] for each sample.

    Args:
        x: Tensor of shape [B, T, C] (raw input time series).
        window: Window size for computing differences (default=1).
        eps: Small constant to avoid division by zero.

    Returns:
        weights: Tensor of shape [B, T] (or [B, T, 1]) containing normalized change magnitudes.
    """
    # Compute the absolute difference across time steps.
    # The difference will be computed along the T (time) dimension.
    diff = torch.abs(x[:, window:] - x[:, :-window])
    # Pad the diff so that output has same time length.
    # We'll pad the first time step with zeros.
    diff = torch.cat([torch.zeros_like(diff[:, :1]), diff], dim=1)  # [B, T, C]

    # You can aggregate across the channel dimension. Here we take the mean.
    diff_mean = diff.mean(dim=-1)  # [B, T]

    # Normalize the differences per sample to [0,1]
    # Avoid dividing by zero by adding a small epsilon.
    min_val = diff_mean.min(dim=1, keepdim=True)[0]
    max_val = diff_mean.max(dim=1, keepdim=True)[0]
    weights = (diff_mean - min_val) / (max_val - min_val + eps)

    return weights  # shape [B, T]

def compute_sample_change_energy(x, window=1, eps=1e-8):
    """
    Computes a change energy score for each sample in the batch.
    
    Args:
        x: Tensor of shape [B, T, C] representing the input sequence.
        window: The window size for computing differences.
        eps: A small constant to prevent division by zero.
        
    Returns:
        energy: Tensor of shape [B] where each element is the sum of the
                absolute differences over time (aggregated over channels)
                for that sample.
    """
    # Compute differences along the time axis.
    # If window==1, this is simply |x[t] - x[t-1]|
    diff = torch.abs(x[:, window:] - x[:, :-window])  # shape: [B, T - window, C]
    
    # Optionally, pad the result (or simply sum over the computed window)
    energy = diff.mean(dim=-1).sum(dim=1)  # Average over channels, then sum over time -> shape: [B]
    
    return energy
def compute_sample_weights(x, window=1, power=1.0):
    """
    Computes a normalized weight for each sample based on change energy.
    
    Args:
        x: Tensor of shape [B, T, C].
        window: The window size to compute differences.
        power: Exponent to emphasize higher values.
        
    Returns:
        weights: Tensor of shape [B], normalized to [0, 1].
    """
    energy = compute_sample_change_energy(x, window=window)
    # Optionally raise energy to a power to emphasize differences.
    energy = energy ** power

    # Normalize the energy per batch (avoid division by zero)
    min_energy = energy.min()
    max_energy = energy.max()
    normalized = (energy - min_energy) / (max_energy - min_energy + 1e-8)
    return normalized

def select_interesting_sample(x, window=1):
    """
    Returns the index of the sample in the batch with the highest total change energy.
    
    Args:
        x: Tensor of shape [B, T, C]
        window: Window size for computing differences.
    
    Returns:
        idx: The index of the sample with the maximum summed change.
    """
    weights = compute_change_weights(x, window=window)  # shape [B, T]
    energy_per_sample = weights.sum(dim=1)  # [B], a high value means more overall change
    # Return the index of the sample with maximum energy
    return torch.argmax(energy_per_sample).item()


