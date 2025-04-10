# demo/visualization.py
import matplotlib.pyplot as plt
import numpy as np
import torch
def plot_step_metrics(metrics):
    """
    Plot error metrics versus diffusion step.
    
    Parameters:
      metrics (list or array): A sequence of scalar error metrics (e.g. MSE) 
        computed at each diffusion (denoising) step.
        
    Returns:
      fig: A matplotlib figure displaying the metrics over diffusion steps.
    """
    # Convert metrics to a NumPy array if necessary.
    metrics = np.array(metrics)
    
    # Create a figure and axes.
    fig, ax = plt.subplots(figsize=(8, 4))
    
    # Plot the metrics as a function of the diffusion step.
    steps = np.arange(len(metrics))
    ax.plot(steps, metrics, marker='o', linestyle='-', color='blue')
    
    # Label axes and title.
    ax.set_xlabel("Reverse Diffusion Step")
    ax.set_ylabel("Metric (e.g., MSE)")
    ax.set_title("Per-Step Error Metrics")
    
    # Optionally add grid.
    ax.grid(True)
    
    # Return the created figure.
    return fig

def plot_diffusion_evolution(latents, model=None, sample_idx=0, channel=0):
    """
    在单个图表中绘制扩散过程的前向演化，使用不同的颜色表示不同的时间步
    
    Args:
        latents (list of Tensors): 扩散过程中的潜在表示列表
        model: 模型对象，用于解码（如果需要）
        sample_idx (int): 要可视化的样本索引
        channel (int): 要可视化的通道
        
    Returns:
        fig (matplotlib.figure.Figure): 展示扩散过程前向演化的图形
    """
    # 选择要展示的时间步
    num_steps = len(latents)
    
    # 只选择4个关键时间步：开始、1/3、2/3和结束
    if num_steps >= 4:
        step_indices = [0, num_steps//3, 2*num_steps//3, num_steps-1]
    else:
        step_indices = list(range(num_steps))
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 为每个关键时间步绘制一条线
    colors = ['blue', 'green', 'orange', 'red']
    labels = ['Original Sample', '1/3 Steps', '2/3 Steps', 'Final Noisy Sample']
    
    for i, step_idx in enumerate(step_indices):
        if i >= len(colors):  # 确保不会超出颜色数量
            break
            
        latent = latents[step_idx]
        # 确保潜在表示是张量并移到CPU
        latent_np = latent.detach().cpu().numpy()
        
        # 选择指定的样本和通道
        slice_1d = latent_np[sample_idx, :, channel]
        
        # 绘制时间序列
        ax.plot(slice_1d, color=colors[i], linewidth=2, label=labels[i])
    
    ax.set_title("Forward Diffusion Process", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Value", fontsize=12)
    
    plt.tight_layout()
    return fig

def plot_noisy_vs_denoised(true_latent, denoised_latent, model=None, sample_idx=0, channel=0):
    """
    Plot a time-series comparison between the decoded true latent and the decoded denoised latent.
    Instead of an image, a line plot is created where the x-axis denotes time.
    The Mean Squared Error (MSE) between the two signals is computed and overlaid
    in the upper right corner.
    
    Parameters:
        true_latent: Tensor of shape [B, T, C] (or [T, C]) – the true latent from the encoder.
        denoised_latent: Tensor with the final latent from the reverse diffusion process.
        model: (Optional) If provided and model.decoder is available, the latents are decoded.
        sample_idx (int): Which sample to select (if a batch).
        channel (int): Which channel (feature) to visualize.
        
    Returns:
        A matplotlib Figure with a line plot and overlaid metric.
    """
    # If a decoder is available, decode both latents.
    if model and hasattr(model, "decoder"):
        device = next(model.parameters()).device
        true_latent = true_latent.to(device)
        denoised_latent = denoised_latent.to(device)
        decoded_true = model.decoder(true_latent)
        decoded_denoised = model.decoder(denoised_latent)
        # Squeeze and convert to NumPy arrays.
        decoded_true = decoded_true.squeeze().detach().cpu().numpy()
        decoded_denoised = decoded_denoised.squeeze().detach().cpu().numpy()
    else:
        decoded_true = true_latent.squeeze().detach().cpu().numpy()
        decoded_denoised = denoised_latent.squeeze().detach().cpu().numpy()
        
    # Extract the time-series.
    if decoded_true.ndim == 3:
        ts_true = decoded_true[sample_idx, :, channel]
    elif decoded_true.ndim == 2:
        ts_true = decoded_true[:, channel]
    else:
        raise ValueError(f"Unexpected shape for true latent decoded: {decoded_true.shape}")

    if decoded_denoised.ndim == 3:
        ts_denoised = decoded_denoised[sample_idx, :, channel]
    elif decoded_denoised.ndim == 2:
        ts_denoised = decoded_denoised[:, channel]
    else:
        raise ValueError(f"Unexpected shape for denoised latent decoded: {decoded_denoised.shape}")

    # Compute Mean Squared Error between the two time series.
    mse = np.mean((ts_true - ts_denoised)**2)

    # Create a line plot.
    fig, ax = plt.subplots(figsize=(8, 4))
    time_axis = np.arange(len(ts_true))
    ax.plot(time_axis, ts_true, label="True Latent", color="blue")
    ax.plot(time_axis, ts_denoised, label="Denoised Latent", color="red", linestyle="--")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.legend()
    
    # Overlay the MSE metric in the upper right corner.
    textstr = f"MSE: {mse:.4f}"
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    fig.suptitle("True vs. Denoised Latent (Decoded)")
    return fig

def plot_forecast_vs_groundtruth(predicted, ground_truth, sample_idx=0, channel=0):
    """
    Plot a line plot comparison between the forecasted output and the ground truth time series.
    Instead of displaying an image, this function plots the time series curves and overlays a metric (MSE)
    in the upper right corner.
    
    Parameters:
      predicted: Tensor or array with forecasted values with shape [B, T, C] or [T, C].
      ground_truth: Tensor or array with ground truth values with shape [B, T, C] or [T, C].
      sample_idx: Index of the sample in the batch (if applicable).
      channel: Channel (feature) to select for visualization.
      
    Returns:
      A matplotlib Figure showing the time series and an overlaid metric.
    """
    # Convert to NumPy arrays if needed.
    if torch.is_tensor(predicted):
        pred_np = predicted.squeeze().cpu().detach().numpy()
    else:
        pred_np = np.array(predicted)
    
    if torch.is_tensor(ground_truth):
        gt_np = ground_truth.squeeze().cpu().detach().numpy()
    else:
        gt_np = np.array(ground_truth)
        
    # Extract the desired time-series.
    if pred_np.ndim == 3:
        ts_pred = pred_np[sample_idx, :, channel]
    elif pred_np.ndim == 2:
        ts_pred = pred_np[:, channel]
    else:
        raise ValueError(f"Unexpected shape for predicted data: {pred_np.shape}")

    if gt_np.ndim == 3:
        ts_gt = gt_np[sample_idx, :, channel]
    elif gt_np.ndim == 2:
        ts_gt = gt_np[:, channel]
    else:
        raise ValueError(f"Unexpected shape for ground truth: {gt_np.shape}")
    
    # Compute MSE between forecast and ground truth.
    mse = np.mean((ts_pred - ts_gt) ** 2)
    
    # Create a line plot.
    fig, ax = plt.subplots(figsize=(8, 4))
    time_axis = np.arange(len(ts_pred))
    ax.plot(time_axis, ts_pred, label="Forecast", color="red")
    ax.plot(time_axis, ts_gt, label="Ground Truth", color="green")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.legend()
    
    # Overlay the MSE metric.
    textstr = f"MSE: {mse:.4f}"
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    fig.suptitle("Forecast vs Ground Truth")
    return fig

def plot_diffusion_steps(latents, model=None, sample_idx=0, channel=0):
    """
    在单个图表中绘制扩散过程的反向演化，使用不同的颜色表示不同的时间步
    
    Args:
        latents (list of Tensors): 扩散过程中的潜在表示列表
        model: 模型对象，用于解码（如果需要）
        sample_idx (int): 要可视化的样本索引
        channel (int): 要可视化的通道
        
    Returns:
        fig (matplotlib.figure.Figure): 展示扩散过程反向演化的图形
    """
    # 选择要展示的时间步
    num_steps = len(latents)
    
    # 只选择4个关键时间步：开始、1/3、2/3和结束
    if num_steps >= 4:
        step_indices = [0, num_steps//3, 2*num_steps//3, num_steps-1]
    else:
        step_indices = list(range(num_steps))
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 为每个关键时间步绘制一条线
    colors = ['red', 'orange', 'green', 'blue']
    labels = ['Initial Noisy Sample', '2/3 Steps', '1/3 Steps', 'Final Denoised Sample']
    
    for i, step_idx in enumerate(step_indices):
        if i >= len(colors):  # 确保不会超出颜色数量
            break
            
        latent = latents[step_idx]
        # 确保潜在表示是张量并移到CPU
        latent_np = latent.detach().cpu().numpy()
        
        # 选择指定的样本和通道
        slice_1d = latent_np[sample_idx, :, channel]
        
        # 绘制时间序列
        ax.plot(slice_1d, color=colors[i], linewidth=2, label=labels[i])
    
    ax.set_title("Reverse Diffusion Process", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Value", fontsize=12)
    
    plt.tight_layout()
    return fig
