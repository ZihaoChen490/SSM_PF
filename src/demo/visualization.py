# demo/visualization.py
import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import numpy as np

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


def plot_noisy_vs_denoised(latents, model=None, sample_idx=0, channel=0):
    """
    Plot a comparison between a noisy latent state and a denoised (final) state.
    Expects each latent in the list to have shape [B, T, C]. This function selects a 
    specific sample (sample_idx) and channel (channel) to create 2D images for visualization.
    """
    if len(latents) < 2:
        return None  # not enough data

    latent_noisy = latents[0]   # assumed shape: [B, T, C]
    latent_final = latents[-1]

    # Decode both latents using the model's decoder if available.
    if model and hasattr(model, "decoder"):
        # Move to correct device and decode:
        img_noisy = model.decoder(latent_noisy.to(next(model.parameters()).device))
        img_final = model.decoder(latent_final.to(next(model.parameters()).device))
        img_noisy = img_noisy.squeeze().cpu().detach().numpy()  # shape: [B, T, C]
        img_final = img_final.squeeze().cpu().detach().numpy()  # shape: [B, T, C]
    else:
        img_noisy = latent_noisy.squeeze().cpu().detach().numpy()
        img_final = latent_final.squeeze().cpu().detach().numpy()
    
    # Select the specified sample and channel.
    # Here, we assume that the decoded images have shape (B, T, C).
    # We extract the sample (sample_idx) and channel (channel).
    img_noisy = img_noisy[sample_idx, :, channel]
    img_final = img_final[sample_idx, :, channel]
    # Expand dims so that shape becomes (T, 1) which is acceptable for imshow.
    img_noisy = np.expand_dims(img_noisy, axis=1)
    img_final = np.expand_dims(img_final, axis=1)

    # Plot side by side
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(img_noisy, cmap='gray', aspect='auto')
    axes[0].set_title("Initial Noise")
    axes[0].axis('off')
    axes[1].imshow(img_final, cmap='gray', aspect='auto')
    axes[1].set_title("After Diffusion")
    axes[1].axis('off')
    fig.suptitle("Noisy vs. Denoised Latent", fontsize=14)
    return fig

def plot_forecast_vs_groundtruth(prediction, ground_truth, sample_idx=0, channel=0):
    """
    Plot the model's forecast vs the ground truth for the sample.
    Assumes both prediction and ground_truth are tensors (or arrays) that can be converted 
    to numpy arrays. If they have extra dimensions, select the sample and channel.
    """
    # Convert tensors to numpy arrays if needed.
    if hasattr(prediction, 'detach'):
        pred_img = prediction.detach().cpu().numpy()
    else:
        pred_img = np.array(prediction)
    if hasattr(ground_truth, 'detach'):
        gt_img = ground_truth.detach().cpu().numpy()
    else:
        gt_img = np.array(ground_truth)
    
    # If images have shape (B, T, C), select the sample and channel.
    if pred_img.ndim == 3:
        pred_img = pred_img[sample_idx, :, channel]
        pred_img = np.expand_dims(pred_img, axis=1)
    if gt_img.ndim == 3:
        gt_img = gt_img[sample_idx, :, channel]
        gt_img = np.expand_dims(gt_img, axis=1)
    
    # Plot side by side
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(pred_img, cmap='gray', aspect='auto')
    axes[0].set_title("Model Forecast")
    axes[0].axis('off')
    axes[1].imshow(gt_img, cmap='gray', aspect='auto')
    axes[1].set_title("Ground Truth")
    axes[1].axis('off')
    fig.suptitle("Forecast vs Ground Truth", fontsize=14)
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
