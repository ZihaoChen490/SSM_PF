import torch
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
from src.utils.tools import extract


def generate_initial_latent(model, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # For example, use a sine wave as input (modify as needed)
    T = model.context_length
    t_axis = np.linspace(0, 2 * np.pi, T)
    x_np = np.sin(t_axis)[None, :, None]  # shape: [1, T, 1]
    x = torch.tensor(x_np, dtype=torch.float32, device=model.device)
    features = torch.zeros_like(x)
    t0 = torch.zeros(1, dtype=torch.long, device=model.device)
    z_start = model.encoder(x, t=t0, features=features)
    return x, features, z_start

def diffusion_inference(model, seed, diffusion_steps):
    """
    Runs the diffusion process for a given number of steps and returns:
      - The decoded reconstruction image,
      - The latent comparison image (noisy vs. denoised),
      - The latent μ heatmap image.
    """
    # Generate initial latent
    x, features, z_start = generate_initial_latent(model, seed)
    
    # Generate noise and run diffusion process for given steps
    torch.manual_seed(seed)
    noise = torch.randn_like(z_start, device=model.device)
    t_val = torch.tensor([diffusion_steps], dtype=torch.long, device=model.device)
    
    z_noisy = model.q_sample(z_start, t_val, noise)
    predicted_noise = model.denoiser(z_noisy, t_val, features)
    z_denoised = z_noisy - predicted_noise  # simplistic denoising
    reconstruction = model.decoder(z_denoised, features)
    
    # Convert reconstruction to a PIL image.
    recon_np = reconstruction[0, :, 0].detach().cpu().numpy()
    # Normalize if necessary:
    recon_np = np.clip(recon_np, 0, 1)
    recon_img = Image.fromarray((recon_np * 255).astype(np.uint8))
    
    # Latent comparison: show channel 0 of noisy and denoised latents.
    noisy_latent = z_noisy[0, :, 0].detach().cpu().numpy()
    denoised_latent = z_denoised[0, :, 0].detach().cpu().numpy()
    fig_cmp, ax_cmp = plt.subplots(1, 2, figsize=(6, 3))
    ax_cmp[0].plot(noisy_latent, color="orange")
    ax_cmp[0].set_title("Noisy Latent (Ch0)")
    ax_cmp[0].axis("off")
    ax_cmp[1].plot(denoised_latent, color="green")
    ax_cmp[1].set_title("Denoised Latent (Ch0)")
    ax_cmp[1].axis("off")
    buf_cmp = BytesIO()
    fig_cmp.savefig(buf_cmp, format="png", bbox_inches="tight")
    buf_cmp.seek(0)
    plt.close(fig_cmp)
    
    # Latent μ heatmap from the denoised latent (simulate using the mean across channels)
    _, mu, _ = model.get_latent_parameters(z_denoised)
    mu_np = mu[0].detach().cpu().numpy()  # shape: [total_length, latent_dim]
    fig_heat, ax_heat = plt.subplots(figsize=(4, 4))
    cax = ax_heat.imshow(mu_np.T, aspect="auto", cmap="viridis")
    ax_heat.set_title("Latent μ Heatmap (Ch0)")
    ax_heat.axis("off")
    buf_heat = BytesIO()
    fig_heat.savefig(buf_heat, format="png", bbox_inches="tight")
    buf_heat.seek(0)
    plt.close(fig_heat)
    
    return recon_img, buf_cmp, buf_heat


# demo/inference.py
import torch

def diffusion_noise_std(model, t, shape):
    """
    Compute the diffusion noise standard deviation for timestep t.
    
    Args:
        model: The diffusion model (which has the attribute `posterior_variance`).
        t (torch.Tensor or int): The current timestep.
        shape: The desired shape for the extracted tensor.
        
    Returns:
        A tensor containing the noise standard deviation (sqrt of posterior variance) at timestep t.
    """
    # Here we assume that 'extract' is a function that extracts a value at time t
    # from a tensor that is shaped [timesteps, ...] and reshapes it to match 'shape'.
    # For example:
    #   sigma2 = extract(model.posterior_variance, t, shape)
    # Then we take the square-root.
    sigma2 = extract(model.posterior_variance, t, shape)
    return torch.sqrt(sigma2 + 1e-8)  # add small epsilon for numerical stability

def simulate_diffusion(model, z_start, features, num_steps, pi, mu, log_var):
    """
    运行扩散过程，只计算和保存关键时间步的潜在表示
    
    Args:
        model: 扩散模型
        z_start: 初始潜在表示
        features: 特征
        num_steps: 扩散步数
        pi, mu, log_var: 潜在参数
        
    Returns:
        forward_latents: 前向扩散的关键时间步潜在表示列表
        reverse_latents: 反向扩散的关键时间步潜在表示列表
    """
    # 确保num_steps不超过模型的时间步数
    num_steps = min(num_steps, model.timesteps - 1)
    
    # 确定关键时间步
    if num_steps >= 4:
        forward_step_indices = [0, num_steps//3, 2*num_steps//3, num_steps-1]
    else:
        forward_step_indices = list(range(num_steps + 1))
    
    # 记录前向扩散过程的关键时间步
    forward_latents = [z_start.detach().cpu()]
    z_current = z_start.clone()
    
    # 前向扩散：从t=0到t=num_steps
    for i in range(1, num_steps + 1):
        t = torch.full((z_start.shape[0],), i, device=model.device, dtype=torch.long)
        
        # 添加噪声
        noise = torch.randn_like(z_current, device=model.device)
        z_noisy = model.q_sample(z_start=z_current, t=t, noise=noise)
        
        # 只保存关键时间步
        if i in forward_step_indices:
            forward_latents.append(z_noisy.detach().cpu())
        
        z_current = z_noisy
    
    # 记录反向扩散过程的关键时间步
    reverse_latents = [z_current.detach().cpu()]
    
    # 反向扩散：从t=num_steps到t=0
    for i in reversed(range(1, num_steps + 1)):
        t = torch.full((z_start.shape[0],), i, device=model.device, dtype=torch.long)
        
        # 预测噪声
        predicted_noise = model.denoiser(z_current, t, features)
        
        # 计算去噪后的潜在表示
        sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t, z_current.shape)
        betas_t = extract(model.betas, t, z_current.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(model.sqrt_one_minus_alphas_cumprod, t, z_current.shape)
        z_denoised = sqrt_recip_alphas_t * (z_current - (betas_t * predicted_noise) / (sqrt_one_minus_alphas_cumprod_t + 1e-8))
        
        # 如果不是最后一步，添加一些噪声
        if i > 1:
            z_denoised += torch.randn_like(z_denoised) * diffusion_noise_std(model, t, z_denoised.shape)
        
        # 更新当前潜在表示
        z_current = z_denoised
        
        # 只保存关键时间步
        if i in forward_step_indices:
            reverse_latents.append(z_current.detach().cpu())
    
    return forward_latents, reverse_latents

import torch
from torch.distributions import Beta


def run_demo_sample_with_noise_strategy(model, bx,by,feats, diffusion_steps, noise_strategy="Standard Gaussian"):
    """
    Runs one sample through forward and reverse diffusion.
    batch is a tuple (bx, by, feats) matching your validation_step signature.
    """
    device = next(model.parameters()).device

    # Move tensors to device
    bx, by = bx.to(device), by.to(device)
    if feats is not None:
        feats = feats.to(device)

    # Extract encoder input: concatenates bx and by in pretrain mode,
    # but here we want the “past” only for the demo.
    x_first = torch.cat([bx, by], dim=1)
    # print(f"[DEBUG] x_first shape: {x_first.shape}, feats shape: {feats.shape if feats is not None else None}"
    # )
    feat_first = feats
    
    t0 = torch.zeros(x_first.shape[0], dtype=torch.long, device=device)
    print(f"[DEBUG] x shape: {x_first.shape}, t0 shape: {t0.shape}, feats shape: {feats.shape if feats is not None else None}")

    with torch.no_grad():
        # encoder returns tuple; first element is latent
        z_start, *_ = model.encoder(x_first, t0, features=feat_first)

    # --- forward diffusion ---
    forward_latents = []
    for t in range(diffusion_steps):
        t_idx = torch.full((z_start.size(0),), t, dtype=torch.long, device=device)

        # pick noise
        if noise_strategy == "Scaled Gaussian":
            noise = 0.8 * torch.randn_like(z_start)
        elif noise_strategy == "Alternative Noise":
            beta = Beta(torch.tensor(0.5, device=device), torch.tensor(0.5, device=device))
            noise = 2 * (beta.sample(z_start.shape).to(device) - 0.5)
        else:  # "Standard Gaussian" or fallback
            noise = torch.randn_like(z_start)

        # assuming p_sample signatures haven’t changed
        z_t = model.p_sample(z_start, t_idx, t, feat_first)
        forward_latents.append(z_t + noise)  # if you want to overlay noise manually

    # --- reverse diffusion ---
    reverse_latents = []
    current = forward_latents[-1]
    for t in reversed(range(diffusion_steps)):
        t_idx = torch.full((current.size(0),), t, dtype=torch.long, device=device)
        # pass in features if your denoiser needs them
        pred_noise = model.denoiser(current, t_idx, features=feat_first)

        # get scalers
        alpha = extract(model.sqrt_alphas_cumprod, t_idx, current.shape)
        sigma = extract(model.sqrt_one_minus_alphas_cumprod, t_idx, current.shape)

        # standard reverse step
        new_latent = (current - sigma * pred_noise) / alpha
        reverse_latents.append(new_latent)
        current = new_latent

    # --- decode final output ---
    with torch.no_grad():
        predicted = model.decoder(current, feat_first)

    # --- diagnostics: per-step MSE ---
    per_step_metrics = [
        torch.mean((z - z_start)**2).item()
        for z in reverse_latents
    ]

    return forward_latents, reverse_latents, predicted.cpu().numpy(), per_step_metrics


def run_demo_sample(model, input_data, diffusion_steps):
    """High-level function to run the diffusion model on an input sample and get outputs for visualization."""
    model.to('cpu')  # or 'cuda' if available and large model (ensure device is consistent)
    x, _, features = model._extract_features(input_data)
    device = next(model.encoder.parameters()).device
    # 1. Encode input data to latent (for conditional diffusion)
    t = torch.randint(0, model.timesteps, (x.shape[0],), device=device).long()
    z_start, pi, mu, log_var, comp_idx = model.encoder(x, t=t, features=features)    
    # 2. Run the reverse diffusion process
    forward_latents, reverse_latents = simulate_diffusion(model, z_start, features, diffusion_steps, pi, mu, log_var)
    final_latent = reverse_latents[-1]
    # 3. Decode the final latent to get output in data space
    output = model.decoder(final_latent) if hasattr(model, "decoder") else final_latent
    # (Assume output is a tensor, squeeze any batch dimension)
    output = output.squeeze(0).cpu()
    return forward_latents, reverse_latents, output
