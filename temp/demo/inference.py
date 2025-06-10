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

def run_demo_sample_with_noise_strategy(model, batch, diffusion_steps, noise_strategy="Standard Gaussian"):
    """
    Runs a demo sample with a chosen noise injection strategy.
    
    Args:
        model: The diffusion model (with frozen encoder/decoder).
        batch: A batch from the DataLoader (expects, e.g., key "past_target").
        diffusion_steps: Number of diffusion steps to simulate.
        noise_strategy: One of:
            - "Standard Gaussian": Use standard normal noise.
            - "Scaled Gaussian": Multiply standard normal noise by a factor (e.g., 0.8).
            - "Alternative Noise": Use a noise sampled from a Beta distribution converted to zero mean.
            
    Returns:
        forward_latents: List of forward (diffused) latent tensors.
        reverse_latents: List of latent tensors at each reverse (denoising) step.
        predicted_output: The final decoded output from the last reverse latent.
        per_step_metrics: List of MSE values computed between reverse latent and z_start at each reverse step.
    """
    device = next(model.parameters()).device
    # Use the first sample in the batch for demonstration.
    sample_idx = 0
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device)
    # Assume the input for the encoder is stored under "past_target".
    # Modify this key if your dataset differs.
    x,_,features = model._extract_features(batch)    
    # Create a dummy time tensor (t=0) for the encoder.
    t_dummy = torch.zeros(x.shape[0], device=device, dtype=torch.long)
    #t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()

    with torch.no_grad():
        # Compute the initial latent representation using the encoder (z_0).
        # We assume model.encoder returns (latent, extra_info).
        z_start, pi, mu, log_var, comp_idx = model.encoder(x, t_dummy, features=features)

    # --------------------
    # Forward diffusion: generate a list of forward latents.
    # --------------------
    forward_latents = []
    for t in range(diffusion_steps):
        # Create a time index tensor for current step.
        t_idx = torch.full((z_start.shape[0],), t, device=device, dtype=torch.long)
        
        # Choose the noise based on strategy.
        if noise_strategy == "Standard Gaussian":
            noise = torch.randn_like(z_start)
        elif noise_strategy == "Scaled Gaussian":
            noise = 0.8 * torch.randn_like(z_start)
        elif noise_strategy == "Alternative Noise":
            # Sample noise from a Beta distribution.
            # Beta(0.5, 0.5) is chosen as an example; adjust alpha and beta as needed.
            beta_dist = Beta(torch.tensor(0.5).to(device), torch.tensor(0.5).to(device))
            # Sample noise with the same shape as z_start; Beta produces samples in [0,1].
            noise_sample = beta_dist.sample(z_start.shape).to(device)
            # Convert to mean zero: transform from [0,1] to [-1,1].
            noise = 2 * (noise_sample - 0.5)
        else:
            noise = torch.randn_like(z_start)
        

        # Forward diffusion: compute z_t from z_0.
        if model.diffusion_mode == "traditional":
            z_t = model.p_sample(z_start,t_idx,t, features)
        elif model.diffusion_mode == "autoregressive":
            z_t = model.p_sample_autoregressive(z_start, t_idx, t, features)
        else:
            raise ValueError("Unknown diffusion mode.")
        forward_latents.append(z_t)
    
    # --------------------
    # Reverse diffusion: iteratively denoise starting from the last forward latent.
    # --------------------
    reverse_latents = []
    current_latent = forward_latents[-1]  # start from the noisiest latent.
    
    # Reverse for-loop: from diffusion_steps-1 down to 0.
    for t in reversed(range(diffusion_steps)):
        t_idx = torch.full((current_latent.shape[0],), t, device=device, dtype=torch.long)
        
        # Predict noise from the denoiser.
        pred_noise = model.denoiser(current_latent, t_idx, features=None)
        
        # Retrieve scaling factors for reverse update.
        sqrt_alphas_cumprod = extract(model.sqrt_alphas_cumprod, t_idx, current_latent.shape)
        sqrt_one_minus_alphas_cumprod = extract(model.sqrt_one_minus_alphas_cumprod, t_idx, current_latent.shape)
        
        # Reverse update similar to your fast_denoise (ignoring potential mask for simplicity).
        new_latent = (current_latent - sqrt_one_minus_alphas_cumprod * pred_noise) / sqrt_alphas_cumprod
        
        reverse_latents.append(new_latent)
        current_latent = new_latent  # update for the next reverse step.
    
    # Decode the final latent to get the predicted output (forecast).
    predicted_output = model.decoder(current_latent)
    
    # --------------------
    # Compute per-step metrics: for example, MSE between each reverse latent and the original latent.
    # (This is only a proxy to assess denoising quality.)
    # --------------------
    per_step_metrics = []
    for latent in reverse_latents:
        mse = torch.mean((latent - z_start) ** 2).item()
        per_step_metrics.append(mse)
    
    return forward_latents, reverse_latents, predicted_output, per_step_metrics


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
