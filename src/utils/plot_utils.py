import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
import torch 
import wandb
import imageio
from src.data import pad_frame_to_multiple

import os
import logging
logging.getLogger("matplotlib.animation").setLevel(logging.WARNING)
from src.utils.tools import extract

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import wandb
import torch.distributed as dist
import os, glob, imageio
from typing import Optional, Dict, List
# Prepare and plot the PDF from your model at timestep=0 (initial latent distribution)
from scipy.stats import norm
from scipy.signal import find_peaks

def create_gif_from_folder(png_folder: str,
                           gif_name: str = "training_evolution.gif",
                           duration: float = 0.5):
    """
    Reads all .png files in `png_folder` (sorted by name) and writes
    them into an animated GIF called `gif_name` in the same folder.
    """
    if not os.path.isdir(png_folder):
        raise FileNotFoundError(f"{png_folder} does not exist")
    png_files = sorted(glob.glob(os.path.join(png_folder, "*.png")))
    if not png_files:
        raise FileNotFoundError(f"No PNGs found in {png_folder}")
    images = [imageio.imread(p) for p in png_files]
    gif_path = os.path.join(png_folder, gif_name)
    imageio.mimsave(gif_path, images, duration=duration)
    print(f"✅ GIF saved to {gif_path}")
    return gif_path


def meta_pretrain(model, x, x_recon, recon_loss, batch, batch_idx, t, features=None, zt=None, x_noisy=None,num=1):

    sample_idx = 0
    with torch.no_grad():
        device = next(model.encoder.parameters()).device

        # 1) Get mixture latents at t=0
        B = x.shape[0]
        t0 = torch.zeros(B, device=device, dtype=torch.long)
        if getattr(model, "encoder_type", None) == 'gaussian':
            z, mu, log_var = model.encoder(x, t=t0, features=features)
            # wrap Gaussian as single‐component mixture
            mu = mu.unsqueeze(2)      # [B, T, 1, D]
            log_var = log_var.unsqueeze(2)
            K = 1
        else:
            z, pi, mu, log_var, comp_idx = model.encoder(x, t=t0, features=features)
            K = mu.shape[2]

        if K == 0:
            print("No latent components: skipping meta_pretrain.")
            return

        # 2) Build batch_sample for indices & item_id
        batch_sample = {}
        if isinstance(batch, dict):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch_sample[k] = v[sample_idx].cpu().numpy()
                else:
                    batch_sample[k] = v
        # fallback for tuple‐style batches: no indices
        ps, pe = 0, model.context_length - 1
        fs, fe = model.context_length, x.shape[1] - 1
        item_id = batch_sample.get("item_id", f"batch{batch_idx}")

        # 3) full_series lookup or fallback
        full_series = None
        if "full_series_dict" in dir(model):
            full_series = model.full_series_dict.get(item_id)
        if full_series is None:
            # reconstruct from x (first channel)
            full_series = x[sample_idx, :, 0].cpu().numpy()

        # 4) time axes
        time_full   = np.arange(len(full_series))
        time_signal = np.arange(x.shape[1])

        # 5) Prepare component reconstructions for spectrum & denoising
        mu_s   = mu[sample_idx]      # [T, K, D]
        lv_s   = log_var[sample_idx]
        std_s  = torch.exp(0.5 * lv_s)
        eps_s  = torch.randn_like(std_s)
        lat_s  = (mu_s + std_s * eps_s).permute(1, 0, 2).to(device)  # [K, T, D]
        if features is not None:
            feat_s = features[sample_idx].unsqueeze(0).expand(K, -1, -1).to(device)
        else:
            feat_s = None
        recon_comps = model.decoder(lat_s, feat_s)[:, :, 0].cpu().numpy()  # [K, T]

        # 6) plot
        colors = plt.cm.Set2.colors
        fig, axs = plt.subplots(1, 5, figsize=(24, 5), constrained_layout=True)

        # — subplot 0: full + recon + windows + loss
        orig = full_series
        recon = x_recon[sample_idx, :, 0].cpu().numpy()
        axs[0].plot(time_full, orig,  'k-', label="Original")
        axs[0].plot(time_full, recon, 'r--', label="Recon")
        axs[0].axvspan(ps, pe + 1, color="blue",  alpha=0.3, label="Past")
        axs[0].axvspan(fs, fe + 1, color="orange",alpha=0.3, label="Future")
        axs[0].text(0.02, 0.95, f"L1={recon_loss:.3f}", transform=axs[0].transAxes,
                    fontsize="small", va="top", bbox=dict(facecolor="white",alpha=0.8))
        axs[0].set_title("Full Series")
        axs[0].legend(fontsize="small")

        # — subplot 1: spectrum comparison
        mag_in = np.abs(np.fft.fftshift(np.fft.fft(orig)))
        axs[1].plot(np.log1p(mag_in), 'k-', lw=1, label="Input")
        for k in range(K):
            mag_r = np.abs(np.fft.fftshift(np.fft.fft(recon_comps[k])))
            axs[1].plot(np.log1p(mag_r), color=colors[k % len(colors)],
                        lw=0.6, alpha=0.7, label=f"Comp{k}")
        axs[1].set_title("Freq Spectrum")
        axs[1].legend(fontsize="x-small", ncol=min(K, 4))

        # — subplot 2: noisy vs denoised latent→signal
        orig_sig = x[sample_idx, :, 0].cpu().numpy()
        axs[2].plot(time_signal, orig_sig, color="gray", lw=0.8, label="Noisy")
        for k in range(K):
            axs[2].plot(time_signal, recon_comps[k], color=colors[k % len(colors)],
                        lw=0.6, alpha=0.7, label=f"Comp{k}")
        axs[2].set_title("Noisy vs Denoised")
        axs[2].legend(fontsize="x-small")

        # — subplot 3: latent‐means histogram
        for k in range(K):
            means = mu_s[:, k, :].flatten().cpu().numpy()
            axs[3].hist(means, bins=10, color=colors[k % len(colors)],
                        alpha=0.6, label=f"M{k}")
        axs[3].set_title("Latent Means")
        axs[3].legend(fontsize="x-small")

        # — subplot 4: latent log‐var histogram
        for k in range(K):
            lvs = lv_s[:, k, :].flatten().cpu().numpy()
            axs[4].hist(lvs, bins=10, color=colors[k % len(colors)],
                        alpha=0.6, label=f"V{k}")
        axs[4].set_title("Latent LogVar")
        axs[4].legend(fontsize="x-small")

        # 7) save & log
        out_dir = Path(model.save_dir) / "visualizations" / str(item_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = out_dir / f"meta_pretrain_epoch{model.current_epoch:03d}_{item_id}_worse_sample_{num}.png"
        fig.savefig(fname, dpi=150)
        # log to wandb
        wandb.log({f"meta_pretrain/{item_id}": wandb.Image(fig, caption=f"Epoch {model.current_epoch} / {item_id}")})
        plt.close(fig)

def Figure_2_plot_pretrain(
    model,
    x,               # Tensor [B, T, C]
    x_recon,           # Tensor [B, T, C]
    features=None,
    sample_idx = 0,
    worst_idx = 1

):
    """
    Updated pretrain visualization for the new batch format.
    """
    import matplotlib.pyplot as plt
    from pathlib import Path
    import wandb

    # window lengths
    L_ctx = model.context_length
    L_pred = model.prediction_length
    
    # device
    device = next(model.encoder.parameters()).device
    x_orig = x.clone()
    x_orig[:, L_ctx:, :] = 0.0
    # extract full unmasked & recon signals
    orig = x.detach().cpu().numpy()       # [B, T, C]
    recon = x_recon.detach().cpu().numpy()# [B, T, C]
    masked_orig = x_orig.detach().cpu().numpy() # [B, T, C]
    B, T, C = orig.shape


    # create masked‐future version of the original

    # get latent params at t=0
    with torch.no_grad():
        t0 = torch.zeros(B, dtype=torch.long, device=device)
        out = model.encoder(x, t=t0, features=features)
        out_masked = model.encoder(x_orig,t=t0, features=features)
        if model.encoder_type.lower() == "gaussian":
            # encoder returned (z, mu, log_var)
            z, mu, log_var = out
            num_components = 1
            # bring them into “[B, T, K, D]” shape if needed
            mu      = mu.unsqueeze(2)      # [B,T,1,D]
            log_var = log_var.unsqueeze(2) # [B,T,1,D]
            pi      = torch.ones(B, T, 1, device=device) / 1.0
            
            _, mu_masked, log_var_masked = out_masked
            mu_masked = mu_masked.unsqueeze(2)      # [B,T,1,D]
            log_var_masked = log_var_masked.unsqueeze(2) # [B,T,1,D]
            pi_masked = torch.ones(B, T, 1, device=device) / 1.0
        else:
            # encoder returned (z, pi, mu, log_var, comp_idx)
            z, pi, mu, log_var, comp_idx = out
            num_components = pi.shape[-1]
            
            _, pi_masked, mu_masked, log_var_masked, comp_idx_masked = out_masked
            # ensure mu/log_var already have shape [B,T,K,D]
        latent_dim = mu.shape[-1]
    x_recon_full = model.decoder(z, features).detach().cpu().numpy()  # [B, T, C]

    # prepare save dir
    save_dir = Path(model.save_dir) / "visualizations" / f"epoch_{model.current_epoch:04d}"
    save_dir.mkdir(parents=True, exist_ok=True)

    # time axes
    time_full = np.arange(T)
    fft_orig_full = np.fft.fft(orig[sample_idx, :, 0])
    fft_orig_mask = np.fft.fft(masked_orig[sample_idx, :, 0])
    # colors
    colors = plt.cm.Set2.colors
    # set up figure: 1 row global + 4 rows local per component
    fig = plt.figure(figsize=(4 * max(3, num_components), 4 * 7))
    import matplotlib.gridspec as gridspec

    gs0 = gridspec.GridSpec(1, 3, top=0.95, bottom=0.75, left=0.05, right=0.95, wspace=0.3)

    # (0,0) full series + windows
    ax0 = fig.add_subplot(gs0[0])
    ax0.plot(time_full, orig[sample_idx, :, 0], color="black", label="Full")
    ax0.axvspan(0, L_ctx,     color="blue",  alpha=0.3, label="Context")
    ax0.axvspan(L_ctx, L_ctx+L_pred, color="red",   alpha=0.3, label="Forecast")
    ax0.set_title("Full Series")
    ax0.set_xlabel("Time")
    ax0.set_ylabel("Value")
    ax0.legend(fontsize="small")

    # (0,1) global signal vs recon
    ax1 = fig.add_subplot(gs0[1])
    ax1.plot(time_full, orig[sample_idx, :, 0],   color="gray", linestyle="-",  lw=0.8, label="Original")
    ax1.plot(time_full, recon[sample_idx, :, 0],  color="blue", linestyle="--", lw=1.0, label="forecast")
    ax1.plot(time_full, x_recon_full[sample_idx, :, 0],  color="red", linestyle="--", lw=0.6, label="Reconstructed")

    ax1.axvline(L_ctx, color="purple", linestyle="--", lw=1.0)
    ax1.set_title("Signal Comparison")
    ax1.set_xlabel("Time")
    ax1.legend(fontsize="small")

    # (0,2) global freq spectrum
    fft_orig = np.fft.fft(orig[sample_idx, :, 0])
    fft_rec  = np.fft.fft(recon[sample_idx, :, 0])
    ax2 = fig.add_subplot(gs0[2])
    ax2.plot(np.log1p(np.abs(np.fft.fftshift(fft_orig))), color="black", lw=0.8, label="Orig Spec")
    ax2.plot(np.log1p(np.abs(np.fft.fftshift(fft_rec))),  color="blue",  lw=1.0, label="Recon Spec")
    ax2.set_title("Freq Spectrum")
    ax2.set_xlabel("Freq Bin")
    ax2.legend(fontsize="small")

    # local: 4 rows × num_components cols
    gs1 = gridspec.GridSpec(8, num_components, top=0.70, bottom=0.05, left=0.05, right=0.95, hspace=0.6)
    cmap   = plt.cm.get_cmap("tab20", num_components)
    colors = [cmap(i) for i in range(num_components)]
    for k in range(num_components):
            # sample latent z_k
            m = mu[sample_idx, :, k, :]       # [T, D]
            v = log_var[sample_idx, :, k, :]  # [T, D]
            std = torch.exp(0.5 * v)
            eps = torch.randn_like(std)
            z_k = (m + eps * std).unsqueeze(0) # [1, T, D]

            # masked‐future version
            m_masked = mu_masked[sample_idx, :, k, :]       # [T, D]
            v_masked = log_var_masked[sample_idx, :, k, :]  # [T, D]
            std_masked = torch.exp(0.5 * v_masked)
            eps_masked = torch.randn_like(std_masked)
            z_k_masked = (m_masked + eps_masked * std_masked).unsqueeze(0) # [1, T, D]
            # reconstructions
            f_k = features[sample_idx].unsqueeze(0) if features is not None else None
            recon_k = model.decoder(z_k, f_k).detach().cpu().numpy()[0, :, 0]
            recon_k_masked = model.decoder(z_k_masked, f_k).detach().cpu().numpy()[0, :, 0]

            # unmasked spectrum
            ax = fig.add_subplot(gs1[0, k])
            fft_k = np.fft.fft(recon_k)
            ax.plot(np.log1p(np.abs(np.fft.fftshift(fft_orig_full))), color="black", lw=0.6)
            ax.plot(np.log1p(np.abs(np.fft.fftshift(fft_k))),       color=colors[k], lw=1.0)
            ax.set_title(f"Comp {k} Spectrum")
            ax.set_xlabel("Freq Bin")

            # unmasked signal
            ax = fig.add_subplot(gs1[1, k])
            ax.plot(time_full, orig[sample_idx, :, 0], color="gray", alpha=0.8, lw=0.6)
            ax.plot(time_full, recon_k,                    color=colors[k], lw=1.0)
            ax.axvline(L_ctx, color="purple", linestyle="--", lw=0.8)
            ax.set_title(f"Comp {k} Signal")



            # masked‐future spectrum
            ax = fig.add_subplot(gs1[2, k])
            fft_k_mask = np.fft.fft(recon_k_masked)  # zero out future in recon
            ax.plot(np.log1p(np.abs(np.fft.fftshift(fft_orig_mask))), color="black", lw=0.6)
            ax.plot(np.log1p(np.abs(np.fft.fftshift(fft_k_mask))),    color=colors[k], lw=1.0)
            ax.set_title(f"Comp {k} Masked Spec")
            ax.set_xlabel("Freq Bin")

            # masked‐future signal
            ax = fig.add_subplot(gs1[3, k])
            ax.plot(time_full, masked_orig[sample_idx, :, 0], color="gray", alpha=0.8, lw=0.6)
            ax.plot(time_full, recon_k_masked,      color=colors[k], lw=1.0)
            ax.axvline(L_ctx, color="purple", linestyle="--", lw=0.8)
            ax.set_title(f"Comp {k} Masked Signal")

            # row 4: full means histogram
            ax = fig.add_subplot(gs1[4, k])
            means_full = m.flatten().cpu().numpy()
            clean_full_means = means_full[np.isfinite(means_full)]
            if clean_full_means.size > 0:
                ax.hist(clean_full_means, bins=15, color=colors[k], alpha=0.6)
            else:
                ax.text(0.5, 0.5, "no data", ha="center")
            ax.set_title(f"Comp {k} Means (full)")

            # row 5: full logvar histogram
            ax = fig.add_subplot(gs1[5, k])
            lv_full = v.flatten().cpu().numpy()
            clean_full_lv = lv_full[np.isfinite(lv_full)]
            if clean_full_lv.size > 0:
                ax.hist(clean_full_lv, bins=15, color=colors[k], alpha=0.6)
            else:
                ax.text(0.5, 0.5, "no data", ha="center")
            ax.set_title(f"Comp {k} LogVar (full)")

            # row 6: masked-future means histogram
            ax = fig.add_subplot(gs1[6, k])
            means_mask = m_masked.flatten().cpu().numpy()
            clean_mask_means = means_mask[np.isfinite(means_mask)]
            if clean_mask_means.size > 0:
                ax.hist(clean_mask_means, bins=15, color=colors[k], alpha=0.6)
            else:
                ax.text(0.5, 0.5, "no data", ha="center")
            ax.set_title(f"Comp {k} Means (masked)")

            # row 7: masked-future logvar histogram
            ax = fig.add_subplot(gs1[7, k])
            lv_mask = v_masked.flatten().cpu().numpy()
            clean_mask_lv = lv_mask[np.isfinite(lv_mask)]
            if clean_mask_lv.size > 0:
                ax.hist(clean_mask_lv, bins=15, color=colors[k], alpha=0.6)
            else:
                ax.text(0.5, 0.5, "no data", ha="center")
            ax.set_title(f"Comp {k} LogVar (masked)")
    fig.suptitle(f"Pretrain Epoch {model.current_epoch}", fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])

    # save & log
    out_path = save_dir / f"Figure_2_pretrain_epoch_{model.current_epoch:04d}_worst_{worst_idx}.png"
    if dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0

    # Only rank 0 saves and logs
    if rank == 0:
        fig.savefig(str(out_path), bbox_inches='tight', dpi=150)
        plt.close(fig)

        try:
            wandb.log({f"Figure_2_pretrain": wandb.Image(str(out_path))})
        except Exception as e:
            print(f"WandB logging failed for image {out_path}: {e}")
    else:
        plt.close(fig)

    # Barrier synchronization ensures all processes wait for rank 0 to finish saving
    if dist.is_initialized():
        dist.barrier()







def log_video_for_item(model, item_id, image_dir="./visualizations"):
    """Combine saved images for an item_id into a video file and log it to wandb."""
    from glob import glob
    import os
    # Get sorted list of image file paths in the directory
    image_files = sorted(glob(os.path.join(str(image_dir), "*.png")))
    if not image_files:
        print(f"No images found in {image_dir} for {item_id}")
        return

    # Read the images into a list of numpy arrays, ensuring each is RGB and padded.
    frames = []
    for img_path in image_files:
        img = imageio.imread(img_path)
        # Ensure the image has 3 channels (convert grayscale or RGBA if necessary)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[-1] == 4:
            img = img[..., :3]
        # Pad the image so that dimensions are divisible by 16
        img = pad_frame_to_multiple(img, multiple=16)
        frames.append(img)
    
    # Define the video file path (a single file)
    video_path = os.path.join(str(image_dir), f"{item_id}_video.mp4")
    
    # Write frames to the video file (adjust fps as needed)
    imageio.mimwrite(video_path, frames, fps=2)
    
    # Log the video file to wandb (wandb.Video expects a single video file path)
    wandb.log({f"video_{item_id}": wandb.Video(video_path, caption=f"Visualization Video for {item_id}")})
    
        

def plot_noise_interpolation(model, x, t, features=None, sample_idx=0, num_steps=6):
    # Ensure sample_idx is valid
    if sample_idx >= x.shape[0]:
        sample_idx = 0

    # Run the encoder to get the latent distribution parameters.
    if model.mode == 'Gaussian':
        z_start, mu, log_var = model.encoder(x, t=t, features=features)
        chosen_mu = mu  # shape: [B, T, latent_dim]
        chosen_std = torch.exp(0.5 * log_var)
    else:
        z_start, pi, mu, log_var, comp_idx = model.encoder(x, t=t, features=features)
        chosen_mu = torch.gather(mu, 2, comp_idx).squeeze(2)
        std_full = torch.exp(0.5 * log_var)
        chosen_std = torch.gather(std_full, 2, comp_idx).squeeze(2)

    # Create a tensor for random noise with the same shape as one sample's latent standard deviation.
    z_rand = torch.randn_like(chosen_std[sample_idx])

    # Create interpolation coefficients between 0 and 1.
    alphas = np.linspace(0, 1, num_steps)
    reconstructions = []
    for alpha in alphas:
        eps = torch.randn_like(chosen_std[sample_idx])
        z_est = chosen_mu[sample_idx] + chosen_std[sample_idx] * eps
        z_interp = (1 - alpha) * z_rand + alpha * z_est
        x_recon_interp = model.decoder(z_interp.unsqueeze(0), features)
        rec_np = x_recon_interp[sample_idx, :, 0].detach().cpu().numpy()
        reconstructions.append(rec_np)

    # Plot the reconstruction curves.
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    time_axis = np.arange(reconstructions[0].shape[0])
    for i, rec in enumerate(reconstructions):
        ax.plot(time_axis, rec, label=f'α = {alphas[i]:.2f}')
    ax.set_title("Reconstruction Interpolation: Random Noise vs Estimated Latent")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Reconstructed Value")
    ax.legend(fontsize="small")
    return fig

def animate_noise_interpolation(model, x, t, features=None, save_dir = None,sample_idx=0, num_steps=10, baseline_mode="random"):
    """
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    device = next(model.encoder.parameters()).device

    # Run the encoder to get latent parameters.
    if model.mode == 'Gaussian':
        z_start, mu, log_var = model.encoder(x, t=t, features=features)
        chosen_mu_full = mu[sample_idx]  # shape: [T, latent_dim]
        chosen_std_full = torch.exp(0.5 * log_var)[sample_idx]  # shape: [T, latent_dim]
    else:
        z_start, pi, mu, log_var, comp_idx = model.encoder(x, t=t, features=features)
        chosen_mu_full = torch.gather(mu, 2, comp_idx).squeeze(2)[sample_idx]  # shape: [T, latent_dim]
        std_full = torch.exp(0.5 * log_var)
        chosen_std_full = torch.gather(std_full, 2, comp_idx).squeeze(2)[sample_idx]  # shape: [T, latent_dim]

    T_val = chosen_mu_full.shape[0]

    # For reconstruction baseline, decode chosen_mu (without noise).
    x_recon_baseline = model.decoder(chosen_mu_full.unsqueeze(0), features[sample_idx].unsqueeze(0))[0, :, 0].detach().cpu().numpy()
    # For latent subplot background, use the original latent representation (first dimension from z_start).
    original_latent = z_start[sample_idx, :, 0].detach().cpu().numpy()
    # For reconstruction, use the original input as background.
    x_original = x[sample_idx, :, 0].detach().cpu().numpy()

    # Compute the estimated latent sample.
    eps_fixed = torch.randn_like(chosen_std_full)
    z_est = chosen_mu_full + chosen_std_full * eps_fixed  # shape: [T, latent_dim]

    # Determine the baseline latent based on the mode.
    if baseline_mode == "random":
        noise = torch.randn_like(z_start)
        z_noisy = model.q_sample(z_start=z_start, t=t, noise=noise)
        baseline_latent = z_noisy[sample_idx]  # shape: [T, latent_dim]
    elif baseline_mode == "chosen":
        baseline_latent = chosen_mu_full
    else:
        raise ValueError(f"Unknown baseline_mode: {baseline_mode}")

    # Precompute interpolation coefficients.
    alphas = np.linspace(0, 1, num_steps)
    recon_list = []         # List to store decoded reconstructions for each α.
    latent_interp_list = [] # List to store interpolated latent vectors.
    for alpha in alphas:
        # Interpolate between baseline and estimated latent.
        z_interp = (1 - alpha) * baseline_latent + alpha * z_est  # [T, latent_dim]
        latent_interp_list.append(z_interp.detach().cpu().numpy())
        # Decode the interpolated latent.
        x_recon_interp = model.decoder(z_interp.unsqueeze(0), features[sample_idx].unsqueeze(0))[0, :, 0].detach().cpu().numpy()
        recon_list.append(x_recon_interp)

    # Create a figure with three subplots.
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    time_axis = np.arange(T_val)

    # ---- Subplot 0: Reconstruction.
    # Plot original input (background) and add a red dashed vertical line for forecast region.
    axs[0].plot(time_axis, x_original, color="black", lw=2, label="Original Input")
    axs[0].axvline(model.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
    line_recon, = axs[0].plot([], [], color="red", lw=2, label="Animated Reconstruction")
    axs[0].set_xlabel("Time Step")
    axs[0].set_ylabel("Signal Value")
    axs[0].legend(fontsize="small")
    axs[0].set_title("Reconstruction (Time Step: 0)")

    # ---- Subplot 1: Latent interpolation.
    axs[1].plot(time_axis, original_latent, color="black", lw=2, label="Original Latent")
    axs[1].axvline(model.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
    line_latent, = axs[1].plot([], [], color="blue", lw=2, label="Animated Latent")
    axs[1].set_xlabel("Time Step")
    axs[1].set_ylabel("Latent Value")
    axs[1].legend(fontsize="small")
    axs[1].set_title("Latent (Time Step: 0)")

    # ---- Subplot 2: Noise distribution.
    z_rand_hist = np.random.randn(1000)
    axs[2].hist(z_rand_hist, bins=30, color="gray", alpha=0.5, label="Noise Distribution")
    init_val = latent_interp_list[0][T_val//2, 0]
    vline = axs[2].axvline(x=init_val, color="red", lw=2, label="Current Latent")
    axs[2].set_xlabel("Value")
    axs[2].set_ylabel("Frequency")
    axs[2].legend(fontsize="small")
    axs[2].set_title("Noise Dist. (Time Step: 0)")

    # Animation functions.
    def init():
        line_recon.set_data([], [])
        line_latent.set_data([], [])
        vline.set_xdata([latent_interp_list[0][T_val//2, 0]])
        for ax in axs:
            ax.set_title(ax.get_title().split(" (Time Step:")[0] + " (Time Step: 0)")
        return line_recon, line_latent, vline

    def update(frame):
        # Update subplot 0: Animated reconstruction.
        line_recon.set_data(time_axis, recon_list[frame])
        axs[0].set_title(f"Reconstruction (Time Step: {frame})")
        # Update subplot 1: Animated latent.
        line_latent.set_data(time_axis, latent_interp_list[frame][:, 0])
        axs[1].set_title(f"Latent (Time Step: {frame})")
        # Update subplot 2: Vertical line position.
        current_val = latent_interp_list[frame][T_val//2, 0]
        vline.set_xdata([current_val])
        axs[2].set_title(f"Noise Dist. (Time Step: {frame})")
        return line_recon, line_latent, vline


    # Save the animation as a GIF.
    from matplotlib.animation import PillowWriter

    ani = FuncAnimation(fig, update, frames=num_steps, init_func=init, blit=True, interval=500)
    try:
        from matplotlib.animation import FFMpegWriter
        writer = FFMpegWriter(fps=30)  # Using FFMpegWriter if available
    except ImportError:
        writer = PillowWriter(fps=2)

    
    save_dir_anim = Path(save_dir) / "diffusion_visualizations"
    save_dir_anim.mkdir(parents=True, exist_ok=True)
    gif_path = save_dir_anim / f"noise_interpolation_{baseline_mode}_epoch_{model.current_epoch:04d}.gif"
    ani.save(str(gif_path), writer=writer)

    # Log the GIF to wandb.
    import wandb
    wandb.log({
        "noise_interpolation_gif": wandb.Video(str(gif_path), caption=f"Noise Interpolation ({baseline_mode}) at epoch {model.current_epoch}")
    })

    plt.close(fig)
    return ani



def plot_latent_distributions(ax, mu, log_var, sample_idx=0, highlight_components=None):
    """
    Plot latent distribution histograms (for μ and log_var) on the given axis.
    All components are plotted in muted gray (without labels), and then the highlighted components
    are overplotted with distinct colors and labeled so they stand out.

    Args:
        ax (matplotlib.axes.Axes): The axis to plot on.
        mu (torch.Tensor): The μ tensor from the encoder, assumed shape [B, T, num_components, latent_dim].
        log_var (torch.Tensor): The log variance tensor, same shape as mu.
        sample_idx (int): Which sample in the batch to use.
        highlight_components (list, optional): List of component indices to highlight.
                                               If None, all components are highlighted.
    """
    import matplotlib.pyplot as plt

    num_components = mu.shape[2]
    if highlight_components is None:
        highlight_components = list(range(num_components))
    
    # First, plot all components in muted gray without labels.
    for comp in range(num_components):
        # Flatten data over time and latent dims.
        mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        log_var_comp = log_var[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        ax.hist(mu_comp, bins=20, alpha=0.4, color="gray", zorder=1)
        ax.hist(log_var_comp, bins=20, alpha=0.3, color="gray", zorder=1)
    
    # Then, overplot only the highlighted components with distinct colors and labels.
    for comp in highlight_components:
        mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        log_var_comp = log_var[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        color_mu = plt.cm.viridis(comp / num_components)
        color_logvar = plt.cm.plasma(comp / num_components)
        ax.hist(mu_comp, bins=20, alpha=0.8, color=color_mu, label=f"μ comp {comp}", zorder=2)
        ax.hist(log_var_comp, bins=20, alpha=0.8, color=color_logvar, label=f"log_var comp {comp}", zorder=2)
    
    ax.set_title("Latent Distributions (μ and log_var)")
    ax.legend(fontsize="small")


def animate_full_latent_evolution_v2(x_original, x_recon, chosen_mu, mu, pi, log_var, sample_idx=0, highlight_component=0):
    # Ensure inputs are 1D numpy arrays.
    x_original = np.asarray(x_original).flatten()
    x_recon = np.asarray(x_recon).flatten()
    chosen_mu = np.asarray(chosen_mu).flatten()
    # Assume that T is defined as the length of the time dimension.
    T = len(x_original)

    # Compute expected latent from the full mixture:
    # expected_mu = sum_{k} π_k * μ_k, where μ has shape [B, T, num_components, latent_dim].
    expected_mu_tensor = (pi.unsqueeze(-1) * mu).sum(dim=2)  # shape: [B, T, latent_dim]
    expected_mu = expected_mu_tensor[sample_idx, :, 0].detach().cpu().numpy().flatten()
    # Create a figure with three subplots side by side.
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    # ---- Ax[0]: Original signal + animated reconstruction ----
    axs[0].plot(np.arange(T), x_original, color="black", lw=2, label="Original")
    axs[0].set_title("Original Signal with Reconstruction")
    axs[0].set_xlabel("Time Step")
    axs[0].set_ylabel("Signal Value")
    line_recon, = axs[0].plot([], [], color="red", lw=2, label="Reconstruction")
    axs[0].legend()

    # ---- Ax[1]: Expected latent (background) + animated chosen latent ----
    axs[1].plot(np.arange(T), expected_mu, color="gray", lw=2, label="Expected Latent")
    axs[1].set_title("Expected vs Animated Chosen Latent")
    axs[1].set_xlabel("Time Step")
    axs[1].set_ylabel("Latent Value")
    line_chosen, = axs[1].plot([], [], color="blue", lw=2, label="Sampled Chosen μ")

    # Adjust y-limits so both expected and chosen latents are visible.
    min_val = min(np.min(expected_mu), np.min(chosen_mu))
    max_val = max(np.max(expected_mu), np.max(chosen_mu))
    margin = 0.1 * (max_val - min_val)
    axs[1].set_ylim(min_val - margin, max_val + margin)
    axs[1].legend()

    # ---- Ax[2]: Latent distribution histograms with moving vertical line ----
    num_components = mu.shape[2]
    # Plot all components' μ in muted gray.
    for comp in range(num_components):
        mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        ax_hist = axs[2]
        ax_hist.hist(mu_comp, bins=20, alpha=0.3, color="lightgray", zorder=1)
    # Overplot the highlighted component in distinct color.
    mu_highlight = mu[sample_idx, :, highlight_component, :].detach().cpu().numpy().flatten()
    color_highlight = plt.cm.viridis(highlight_component / num_components)
    ax_hist.hist(mu_highlight, bins=20, alpha=0.8, color=color_highlight, zorder=2, label=f"μ comp {highlight_component}")
    # Initialize a vertical line to indicate the current chosen latent value.
    vline = axs[2].axvline(x=mu_highlight[0], color="red", lw=2, zorder=3, label="Current μ")
    axs[2].set_title("Latent Distribution (μ)")
    axs[2].set_xlabel("Value")
    axs[2].set_ylabel("Frequency")
    axs[2].legend(fontsize="small")

    # ---- Define animation functions ----
    def init():
        line_recon.set_data([], [])
        line_chosen.set_data([], [])
        vline.set_xdata([mu_highlight[0]])  # Ensure it's a sequence
        return line_recon, line_chosen, vline

    def update(frame):
        # Update Ax[0]: Reconstruction line.
        xdata = np.arange(frame + 1)
        ydata_recon = x_recon[:frame + 1]
        line_recon.set_data(xdata, ydata_recon)
        
        # Update Ax[1]: Animated chosen latent.
        ydata_chosen = chosen_mu[:frame + 1]
        line_chosen.set_data(xdata, ydata_chosen)
        
        # Update Ax[2]: Move the vertical line to the current chosen latent value.
        current_val = chosen_mu[frame]
        vline.set_xdata([current_val])
        
        return line_recon, line_chosen, vline

    ani = animation.FuncAnimation(fig, update, frames=T, init_func=init, blit=True, interval=100)
    plt.close(fig)
    return ani



def autoregressive_stitching_reconstruction(model, x, z_start, features, device):
    """
    Reconstruct the full latent by autoregressively stitching together denoised segments.
    For each diffusion step, the useful (future) region of the denoised latent is computed,
    and its values overwrite the corresponding indices in a final latent tensor.
    This implements the "last denoised segment" strategy (no averaging in the overlap).

    Args:
        model: The diffusion model containing encoder, denoiser, decoder, and diffusion parameters.
        x: Input batch (e.g. time series), shape (B, total_length, input_dim).
        z_start: The initial latent computed by the encoder, shape (B, total_length, latent_dim).
        features: Additional features for conditioning.
        device: Torch device.

    Returns:
        reconstruction: The final decoded reconstruction (after stitching) from the latent.
        final_latent: The stitched latent representation (B, total_length, latent_dim).
    """
    # Total time series length (context + prediction) and number of diffusion steps.
    T = model.timesteps
    
    # Compute the state slice length (L) and overlap (roughly one-third of L).
    L_float = (model.prediction_length) / (T-1 )
    L = int(round(L_float))
    total_length = model.context_length + model.prediction_length
    # Create a container for the final latent (initialized to zeros).
    final_latent = torch.zeros(z_start.shape[0], total_length, z_start.shape[2], device=device)
    
    # Loop over each diffusion step.
    for cur_t in reversed(range(0, model.timesteps)):
        # Define the current slice indices.
        t_cur = torch.full((x.shape[0],), cur_t, device=device, dtype=torch.long)

        mask, future_mask = model.mask_by_t(z_start, t_cur)
        # Forward diffusion step: get the noisy latent.
        z_noisy = model.q_sample_autoregressive(z_start, t=t_cur)
        
        # Denoise using the denoiser network.
        predicted_noise = model.denoiser(z_noisy, t=t_cur, features=features)
        sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_cur, z_start.shape)
        betas_t = extract(model.betas, t_cur, z_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(model.sqrt_one_minus_alphas_cumprod, t_cur, z_start.shape)
        
        # Compute the denoised latent for this step.
        z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / sqrt_one_minus_alphas_cumprod_t
    
    # Once the final latent is fully constructed, decode it to obtain the reconstruction.
    reconstruction = model.decoder(z_denoised, features)
    return reconstruction, z_denoised


def plot_masked_reconstructions(model, x, z_start, features, device, mask_configs, sample_idx=0, save_dir=None):
    """
    Given a latent z_start for a given sample, this function applies different binary masks
    to the latent and decodes them. It then plots:
      - The binary mask (using the first channel of z_start) in the top row.
      - The corresponding reconstruction (decoded from the masked latent) in the bottom row.
    
    It also shows the original input and full (unmasked) reconstruction for comparison.
    
    Args:
        model: The diffusion model (which contains a decoder).
        x (Tensor): Input batch of shape [B, T, input_dim].
        z_start (Tensor): The latent representation for x (B, total_length, latent_dim).
        features (Tensor): Additional conditioning features.
        device: Torch device.
        mask_configs (list): A list of dicts, each with:
            - "name": a name for the configuration.
            - "mask_range": a tuple (start, end) specifying the time indices to set to 0.
              If None, no masking is applied.
        sample_idx (int): Which sample in the batch to visualize.
        save_dir (str or Path, optional): Directory to save the figure.
        
    Returns:
        fig: The matplotlib figure.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path
    import wandb

    # Get the original reconstruction (without masking) for comparison.
    z_orig = z_start[sample_idx].detach()  # shape: (total_length, latent_dim)
    z_orig_unsq = z_orig.unsqueeze(0)       # shape: (1, total_length, latent_dim)
    if features is not None:
        curt_features = features[sample_idx].unsqueeze(0)  # shape: (1, feature_dim)
    else:
        curt_features = None
    recon_orig = model.decoder(z_orig_unsq, curt_features)
    recon_orig_np = recon_orig[0, :, 0].detach().cpu().numpy()
    
    # Also extract the original input signal (assumed to be in x's first channel).
    x_orig = x[sample_idx, :, 0].detach().cpu().numpy()
    t = torch.randint(0, model.timesteps, (x.shape[0],), device=device).long()
    n_configs = len(mask_configs)
    # Create a figure with 2 rows and n_configs columns.
    fig, axes = plt.subplots(2, n_configs, figsize=(5 * n_configs, 8))
    if n_configs == 1:
        axes = axes.reshape(2, 1)

    for i, config in enumerate(mask_configs):
        name = config.get("name", f"Config {i}")
        mask_range = config.get("mask_range", None)
        # Create a mask of ones (same shape as one sample's latent: [total_length, latent_dim]).
        mask = torch.ones_like(z_start[sample_idx], device=device)
        if mask_range is not None:
            start, end = mask_range
            mask[start:end, :] = 0.0  # zero-out the specified region.
        
        # Plot the mask (we plot only the first channel for visualization).
        mask_np = mask[:, 0].detach().cpu().numpy()
        axes[0, i].plot(mask_np, marker='o', linestyle='-', color='black')
        axes[0, i].set_title(f"Mask: {name}")
        axes[0, i].set_ylim([-0.2, 1.2])
        axes[0, i].set_xlabel("Time Step")
        axes[0, i].set_ylabel("Mask Value")
        if curt_features is not None:
            new_curt_features = curt_features * mask
        else:
            new_curt_features = None
        # Apply the mask to the latent for this sample.
        #masked_latent = z_start[sample_idx] * mask
        masked_latent = model.encoder(x* mask, t=t, features=new_curt_features)[0][sample_idx] 
        masked_latent_unsq = masked_latent.unsqueeze(0)
        recon_masked = model.decoder(masked_latent_unsq, new_curt_features)
        recon_masked_np = recon_masked[0, :, 0].detach().cpu().numpy()
        
        # Plot the reconstructions.
        axes[1, i].plot(x_orig, color='gray', lw=2, label='Original Input')
        axes[1, i].plot(recon_orig_np, color='blue', linestyle='--', lw=2, label='Full Reconstruction')
        axes[1, i].plot(recon_masked_np, color='red', lw=2, label=f'Masked ({name})')
        axes[1, i].set_title(f"Reconstruction with {name}")
        axes[1, i].set_xlabel("Time Step")
        axes[1, i].legend(fontsize="small")
    
    fig.tight_layout()
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / "masked_reconstructions.png"
        fig.savefig(str(out_path))
        # Log the saved image to WandB.
        wandb.log({"masked_reconstructions": wandb.Image(str(out_path))})
    else:
        # Alternatively, log the figure without saving to disk.
        wandb.log({"masked_reconstructions": wandb.Image(fig)})
    return fig


def one_step_denoise_viz(model, z_start, features, sample_idx, device):
    # 1) move everything to device
    schedule = {
        # these are 1‑D tensors of length timesteps
        "sqrt_recip_alphas": model.sqrt_recip_alphas.to(device),
        "betas":               model.betas.to(device),
        "sqrt_one_minus_alphas_cumprod": model.sqrt_one_minus_alphas_cumprod.to(device),
    }

    # 2) slice out our single example
    z0   = z_start[sample_idx: sample_idx+1].to(device)    # [1, T, C]
    if features is not None:
        feat = features[sample_idx:    sample_idx+1].to(device)  # [1, T, F]
    else:
        feat = None
    # 3) pick t=1 (one‑step)
    t = torch.ones(1, dtype=torch.long, device=device)

    # 4) forward q_sample
    z_noisy = model.q_sample(z_start=z0, t=t)

    # 5) predict noise
    ε_pred = model.denoiser(z_noisy, t, feat)

    # 6) pull out the scalars for this t
    α_t = schedule["sqrt_recip_alphas"][t]                       # [1]
    β_t = schedule["betas"][t]
    σ_t = schedule["sqrt_one_minus_alphas_cumprod"][t]

    # reshape to broadcast
    α_t = α_t.view(1,1,1)
    β_t = β_t.view(1,1,1)
    σ_t = σ_t.view(1,1,1)

    # 7) one‐step reverse (denoise)
    #    x̂0 = (z_t - σ_t ε_pred) / α_t
    z_denoised = (z_noisy - σ_t * ε_pred) / α_t

    # 8) decode to signal–space
    with torch.no_grad():
        x_noisy    = model.decoder(z_noisy,    feat)[0, :, 0].cpu().numpy()
        x_denoised = model.decoder(z_denoised, feat)[0, :, 0].cpu().numpy()

    return x_noisy, x_denoised


# def Figure_3_plot_diffusion(model, x, z_start, features, device, vis_dir, final_step, step_interval=5):
#     """
#     Generate a composite static figure showing diffusion evolution snapshots,
#     with rows representing different plot types and columns representing 
#     diffusion steps (snapshots). The five plot types are:
#       1. Original vs. Reconstruction (with a vertical line marking the context window)
#       2. Noisy vs. Denoised Latent
#       3. Noise Distribution Histogram with Gaussian overlay
#       4. Frequency Spectrum: Original vs. Reconstruction
#       5. Frequency Spectrum: Noisy vs. Denoised Latent

#     The figure is saved to disk as a PNG and logged to Weights & Biases.
#     """
#     import os
#     import numpy as np
#     import matplotlib.pyplot as plt
#     from scipy.stats import norm
#     import wandb
#     from pathlib import Path
#     latent_length = z_start.shape[1]  # total length of the latent
#     # mask_configs = [
#     #     {"name": "No Mask", "mask_range": None},
#     #     {"name": "Mask First 10%", "mask_range": (0, int(latent_length * 0.1))},
#     #     {"name": "Mask First 30%", "mask_range": (0, int(latent_length * 0.3))},
#     #     {"name": "Mask First 50%", "mask_range": (0, int(latent_length * 0.5))},
#     #     {"name": "Mask First 70%", "mask_range": (0, int(latent_length * 0.7))},
#     #     {"name": "Mask First 90%", "mask_range": (0, int(latent_length * 0.9))},
#     #     {"name": "Mask First 100%", "mask_range": (0, int(latent_length * 1.0))},
#     # ]
#     mask_configs = [
#         {"name": "No Mask", "mask_range": None},
#         {"name": "Mask last 10%", "mask_range": (-int(latent_length * 0.1),int(latent_length))},
#         {"name": "Mask last 30%", "mask_range": (-int(latent_length * 0.3),int(latent_length))},
#         {"name": "Mask last 50%", "mask_range": (-int(latent_length * 0.5),int(latent_length))},
#         {"name": "Mask last 70%", "mask_range": (-int(latent_length * 0.7),int(latent_length))},
#         {"name": "Mask last 90%", "mask_range": (-int(latent_length * 0.9),int(latent_length))},
#         {"name": "Mask last 100%","mask_range": (-int(latent_length * 1.0),int(latent_length))},
#     ]

#     fig = plot_masked_reconstructions(model, x, z_start, features, device, mask_configs, sample_idx=0, save_dir=vis_dir)

    
#     sample_idx = 2  # selected sample index
#     palette = plt.get_cmap("tab10").colors   # colors for signals and lines
#     alt_palette = plt.get_cmap("Set2").colors  # colors for overlays

#     # Extract the original signal (first channel) from x.
#     original_signal = x[sample_idx, :, 0].detach().cpu().numpy()

#     # Prepare dictionaries for outputs.
#     reconstructed_signals = {}
#     noisy_latents = {}
#     denoised_latents = {}

#     T = model.timesteps
#     total_length = model.prediction_length

#     if model.diffusion_mode == "conditional":
#         for cur_t in range(model.timesteps):
#             t_cur = torch.full((x.shape[0],), cur_t, device=device, dtype=torch.long)
#             z_noisy = model.q_sample(z_start=z_start, t=t_cur)
#             if features is not None:
#                 current_features = features
#                 cur_feat = current_features[sample_idx].unsqueeze(0)
#             else:
#                 cur_feat = None
#             predicted_noise = model.denoiser(z_noisy, t=t_cur, features=features)
#             sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_cur, z_start.shape)
#             betas_t = extract(model.betas, t_cur, z_start.shape)
#             sqrt_one_minus_alphas_cumprod_t = extract(model.sqrt_one_minus_alphas_cumprod, t_cur, z_start.shape)
#             z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / (sqrt_one_minus_alphas_cumprod_t + 1e-8)
#             z_dec = z_denoised[sample_idx].detach()
#             if z_dec.dim() == 1:
#                 z_dec = z_dec.unsqueeze(-1)
#             z_dec = z_dec.unsqueeze(0)
#             # x_recon_current = model.decoder(z_dec, cur_feat)
#             x_noisy, x_recon = one_step_denoise_viz(model, z_start, features, sample_idx=42, device=device)
#             x_recon_current = x_recon
#             reconstructed_signals[cur_t] = x_recon_current[0, :, 0].detach().cpu().numpy()
#             noisy_latents[cur_t] = z_noisy[sample_idx, :, 0].detach().cpu().numpy()
#             denoised_latents[cur_t] = z_denoised[sample_idx, :, 0].detach().cpu().numpy()

#     elif model.diffusion_mode == "autoregressive":
#         L_float = (total_length) / (T - 1)
#         L = int(round(L_float))
#         for cur_t in range(model.timesteps):
#             current_mask = torch.zeros_like(z_start, device=device)
#             current_future_mask = torch.zeros_like(z_start, device=device)
            
#             mask_start = cur_t * L
#             mask_end = model.context_length + mask_start
#             current_mask[:, mask_start:mask_end, :] = 1.0

#             future_mask_start = (cur_t + 1) * L
#             future_mask_end = model.context_length + future_mask_start
#             if future_mask_end > total_length:
#                 future_mask_end = total_length
#                 future_mask_start = max(0, total_length - model.context_length)
#             current_future_mask[:, future_mask_start:future_mask_end, :] = 1.0

#             z_start_masked = z_start
#             t_cur = torch.full((x.shape[0],), cur_t, device=device, dtype=torch.long)
#             z_noisy = model.q_sample(z_start=z_start_masked, t=t_cur)
#             if features is not None:
#                 current_features = features
#                 cur_feat = current_features[sample_idx].unsqueeze(0)
#             else:
#                 current_features = features
#                 cur_feat = None
#             predicted_noise = model.denoiser(z_noisy, t=t_cur, features=current_features)
#             sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_cur, z_start.shape)
#             betas_t = extract(model.betas, t_cur, z_start.shape)
#             sqrt_one_minus_alphas_cumprod_t = extract(model.sqrt_one_minus_alphas_cumprod, t_cur, z_start.shape)
#             z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / (sqrt_one_minus_alphas_cumprod_t + 1e-8)
#             z_dec = z_denoised[sample_idx].detach()
#             if z_dec.dim() == 1:
#                 z_dec = z_dec.unsqueeze(-1)
#             z_dec = z_dec.unsqueeze(0)
#             x_recon_current = model.decoder(z_dec, cur_feat)
            
#             reconstructed_signals[cur_t] = x_recon_current[0, :, 0].detach().cpu().numpy()
#             noisy_latents[cur_t] = z_noisy[sample_idx, :, 0].detach().cpu().numpy()
#             denoised_latents[cur_t] = z_denoised[sample_idx, :, 0].detach().cpu().numpy()
#     else:
#         raise ValueError(f"Unknown diffusion mode: {model.diffusion_mode}")
#     snapshots = list(range(0, final_step, step_interval))
#     if snapshots[-1] != final_step:
#         snapshots.append(final_step)
    
#     n_rows = 5
#     n_cols = len(snapshots)
#     fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
#     if n_cols == 1:
#         axes = axes.reshape(n_rows, 1)

#     for col, t in enumerate(snapshots):
#         orig = original_signal
#         recon = reconstructed_signals[t]
#         latent_noisy = noisy_latents[t]
#         latent_denoised = denoised_latents[t]
        
#         # Row 0: Original vs. Reconstruction with metric (e.g., MSE)
#         ax = axes[0, col]
#         ax.plot(orig, color=palette[0], label='Original', linewidth=1.8)
#         ax.plot(recon, color=palette[1], label='Recon', linewidth=1.8, linestyle='--')
#         ctx_boundary = model.context_length
#         ax.axvline(x=ctx_boundary, color='gray', linestyle='--', lw=1.5,
#                    label='Context-Forecast Boundary' if col == 0 else None)
#         mse_val = np.mean((orig - recon) ** 2)
#         ax.text(0.05, 0.9, f"MSE: {mse_val:.3f}", transform=ax.transAxes, fontsize=8, color='black')
#         ax.set_title(f"t={t}\nOrig vs. Recon", fontsize=10)
#         if col == 0:
#             ax.set_ylabel("Signal", fontsize=10)
#         ax.legend(fontsize='x-small')
#         ax.set_xlabel("Time", fontsize=8)
        
#         # Row 1: Noisy vs. Denoised Latent with metric (e.g., L2 norm)
#         ax = axes[1, col]
#         ax.plot(latent_noisy, color=palette[2], label='Noisy', linewidth=1.5)
#         ax.plot(latent_denoised, color=palette[3], label='Denoised', linewidth=1.5, linestyle='--')
#         l2_val = np.linalg.norm(latent_noisy - latent_denoised) / (np.linalg.norm(latent_noisy) + 1e-8)
#         ax.text(0.05, 0.9, f"L2: {l2_val:.3f}", transform=ax.transAxes, fontsize=8, color='black')
#         ax.set_title(f"t={t}\nLatents", fontsize=10)
#         if col == 0:
#             ax.set_ylabel("Latent", fontsize=10)
#         ax.legend(fontsize='x-small')
#         ax.set_xlabel("Time", fontsize=8)
        
#         # Row 2: Noise Distribution Histogram with Gaussian overlay and metric (e.g., KL divergence)
#         ax = axes[2, col]
#         noise_vals = latent_noisy - latent_denoised
#         noise_vals = np.nan_to_num(noise_vals, nan=0.0, posinf=0.0, neginf=0.0)
#         n_vals, bins, patches = ax.hist(noise_vals, bins=30, density=True,
#                                         color=alt_palette[2], alpha=0.6, edgecolor='black', label='Noise Hist.')
#         mu_noise = np.mean(noise_vals)
#         std_noise = np.std(noise_vals)
#         xmin, xmax = bins[0], bins[-1]
#         x_gauss = np.linspace(xmin, xmax, 100)
#         p_gauss = norm.pdf(x_gauss, mu_noise, std_noise)
#         ax.plot(x_gauss, p_gauss, 'r-', lw=1.5, label='Gaussian Fit')
#         # For a KL divergence metric, compare with a standard Gaussian.
#         kl_div = np.sum(np.where(p_gauss > 0, p_gauss * np.log(p_gauss / (norm.pdf(x_gauss, 0, 1) + 1e-8)), 0))
#         ax.text(0.05, 0.9, f"KL: {kl_div:.3f}", transform=ax.transAxes, fontsize=8, color='black')
#         ax.set_title(f"t={t}\nNoise Dist.", fontsize=10)
#         if col == 0:
#             ax.set_ylabel("Density", fontsize=10)
#         ax.legend(fontsize='x-small')
#         ax.set_xlabel("Noise", fontsize=8)
        
#         # Row 3: Frequency Spectrum of Original vs. Reconstruction with spectral error.
#         ax = axes[3, col]
#         orig_freq = np.abs(np.fft.rfft(orig))
#         recon_freq = np.abs(np.fft.rfft(recon))
#         ax.plot(orig_freq, color=palette[4], label='Orig Freq', linewidth=1.5)
#         ax.plot(recon_freq, color=palette[5], label='Recon Freq', linewidth=1.5, linestyle='--')
#         sc_orig_recon = np.linalg.norm(orig_freq - recon_freq) / (np.linalg.norm(orig_freq) + 1e-8)
#         ax.text(0.05, 0.9, f"SC: {sc_orig_recon:.3f}", transform=ax.transAxes, fontsize=8, color='black')
#         ax.set_title(f"t={t}\nFreq: Orig vs. Recon", fontsize=10)
#         if col == 0:
#             ax.set_ylabel("Magnitude", fontsize=10)
#         ax.legend(fontsize='x-small')
#         ax.set_xlabel("Freq Bin", fontsize=8)
        
#         # Row 4: Frequency Spectrum of Noisy vs. Denoised Latent with spectral error.
#         ax = axes[4, col]
#         noisy_freq = np.abs(np.fft.rfft(latent_noisy))
#         denoised_freq = np.abs(np.fft.rfft(latent_denoised))
#         ax.plot(noisy_freq, color=palette[6], label='Noisy Freq', linewidth=1.5)
#         ax.plot(denoised_freq, color=palette[7], label='Denoised Freq', linewidth=1.5, linestyle='--')
#         sc_noisy_denoised = np.linalg.norm(noisy_freq - denoised_freq) / (np.linalg.norm(noisy_freq) + 1e-8)
#         ax.text(0.05, 0.9, f"SC: {sc_noisy_denoised:.3f}", transform=ax.transAxes, fontsize=8, color='black')
#         ax.set_title(f"t={t}\nFreq: Noisy vs Denoised", fontsize=10)
#         if col == 0:
#             ax.set_ylabel("Magnitude", fontsize=10)
#         ax.legend(fontsize='x-small')
#         ax.set_xlabel("Freq Bin", fontsize=8)
    
#     plt.tight_layout()
#     fig.suptitle("Diffusion Denoising Snapshots (Rows: Plot Types, Columns: Time Steps)", fontsize=16)
#     fig.subplots_adjust(top=0.92)
    
#     vis_dir = os.path.join(str(vis_dir), "visualizations")
#     os.makedirs(vis_dir, exist_ok=True)
    
#     out_path = os.path.join(vis_dir, f"Figure_3_diffusion_epoch_{model.current_epoch}_sample_{sample_idx}.png")
#     plt.savefig(out_path)
#     plt.close(fig)
#     wandb.log({"diffusion_snapshots": wandb.Image(out_path)})
#     return fig



def _plot_orig_vs_recon(
    ax: plt.Axes,
    orig: np.ndarray,
    recon: np.ndarray,
    ctx_boundary: int,
):
    """Row 0: Original vs. Reconstruction with MSE annotation."""
    ax.plot(orig, label="Original", linewidth=1.5)
    ax.plot(recon, linestyle="--", label="Reconstructed", linewidth=1.5)
    ax.axvline(ctx_boundary, color="gray", linestyle="--", label="Boundary")
    mse = np.mean((orig - recon) ** 2)
    ax.text(0.02, 0.90, f"MSE={mse:.3f}", transform=ax.transAxes, fontsize=8)
    ax.set_title("Orig vs. Recon", fontsize=9)
    ax.set_xlim(0, len(orig) - 1)


def _plot_latent_compare(
    ax: plt.Axes,
    noisy: np.ndarray,
    denoised: np.ndarray,
):
    """Row 1: Noisy vs. Denoised latent with relative L2 norm."""
    ax.plot(noisy, label="Noisy", linewidth=1.2)
    ax.plot(denoised, linestyle="--", label="Denoised", linewidth=1.2)
    rel_l2 = np.linalg.norm(noisy - denoised) / (np.linalg.norm(noisy) + 1e-8)
    ax.text(0.02, 0.90, f"L2={rel_l2:.3f}", transform=ax.transAxes, fontsize=8)
    ax.set_title("Latent Denoising", fontsize=9)
    ax.set_xlim(0, len(noisy) - 1)


def _plot_noise_histogram(
    ax: plt.Axes,
    noise: np.ndarray,
):
    """Row 2: Noise histogram with Gaussian overlay and KL to N(0,1)."""
    noise = np.nan_to_num(noise)
    counts, bins, _ = ax.hist(noise, bins=30, density=True, alpha=0.6, label="Noise")
    mu, sigma = noise.mean(), noise.std()
    xs = np.linspace(bins[0], bins[-1], 200)
    pdf = norm.pdf(xs, mu, sigma)
    ax.plot(xs, pdf, 'r-', lw=1.2, label="Fit")
    kl = np.sum(pdf * np.log((pdf + 1e-8) / (norm.pdf(xs, 0, 1) + 1e-8)))
    ax.text(0.02, 0.90, f"KL={kl:.3f}", transform=ax.transAxes, fontsize=8)
    ax.set_title("Noise Dist.", fontsize=9)


def _plot_freq(
    ax: plt.Axes,
    a: np.ndarray,
    b: np.ndarray,
    title: str
):
    """Rows 3 & 4: Frequency spectrum compare with spectral contrast metric."""
    fa = np.abs(np.fft.rfft(a))
    fb = np.abs(np.fft.rfft(b))
    ax.plot(fa, label=f"A", linewidth=1.2)
    ax.plot(fb, linestyle="--", label=f"B", linewidth=1.2)
    sc = np.linalg.norm(fa - fb) / (np.linalg.norm(fa) + 1e-8)
    ax.text(0.02, 0.90, f"SC={sc:.3f}", transform=ax.transAxes, fontsize=8)
    ax.set_title(title, fontsize=9)



def Figure_3_plot_diffusion(
    model,
    x: torch.Tensor,               
    features: torch.Tensor = None,
    device: torch.device = None,
    final_step: int = 100,
    step_interval: int = 10,
    sample_idx: int = 0,
):
    """
    Updated to compute MSE/MAE and add original feature line + vertical context line.
    """
    B, T, C = x.shape
    assert 0 <= sample_idx < B
    device = device or next(model.parameters()).device

    x = x.to(device)
    # original signal
    orig = x[sample_idx, :, 0].cpu().numpy()

    if features is not None:
        features = features.to(device)

    # Mask out future for encoding
    x_masked = x.clone()
    x_masked[:, model.context_length:, :] = 0.0

    # Extract SSM features once (original feature)
    t0 = torch.full((B,), model.timesteps - 1, device=device, dtype=torch.long)
    f_start = model.encoder.main_backbone(x_masked, t0, features)[sample_idx:sample_idx+1].detach()
    orig_feat = f_start[0, :, 0].cpu().numpy()
    with torch.no_grad():
        _, _, mu0_flat, lv0_flat, comp0 = model.ssm_to_latent(f_start)
    mu_orig = mu0_flat[0, torch.arange(x.size(1)), comp0[0], 0].cpu().numpy()
    lv_orig = lv0_flat[0, torch.arange(x.size(1)), comp0[0], 0].cpu().numpy()

   

    # Prepare storage
    steps = list(range(0, final_step, step_interval))
    if steps[-1] != final_step - 1:
        steps.append(final_step - 1)
    n_cols = len(steps)
    fig, axes = plt.subplots(7, n_cols, figsize=(3*n_cols, 21), squeeze=False)
    # Plot
    row_titles = [
        "Signal Orig vs Recon",
        "Feature: Orig vs Noisy vs Denoised",
        "μ(t)",
        "log σ²(t)",
        "Freq Spec",
        "Hist μ",
        "Hist log σ²",
    ]
    recon_signals = {}
    noisy_feats = {}
    denoised_feats = {}
    mu_seq = {}
    lv_seq = {}
    recon_mu_signals = {}
    recon_z_signals = {}
    recon_diff_signals = {}
    # Collect snapshots
    for col, t in enumerate(steps):
        t_tensor = torch.full((1,), t, device=device, dtype=torch.long)
        noise = torch.randn_like(f_start)
        f_noisy = model.q_sample(f_start, t_tensor, noise)
        eps_pred = model.denoiser(f_noisy, t_tensor, features)
        sb = extract(model.sqrt_recip_alphas, t_tensor, noise.shape)
        som = extract(model.sqrt_one_minus_alphas_cumprod, t_tensor, noise.shape)
        bet = extract(model.betas, t_tensor, noise.shape)
        f_denoised = sb * (f_noisy - bet * eps_pred / som)

        if hasattr(model, "decoder_from_features"):
            x_recon = model.decoder_from_features(f_denoised, features)[0, :, 0].cpu().numpy()
            mu_seq[t] = np.zeros(T)
            lv_seq[t] = np.zeros(T)
        else:
            z_pred, pi, mu_flat, logvar_flat, comp_idx = model.ssm_to_latent(f_denoised)
            x_recon = model.decoder(z_pred, features)[0, :, 0].cpu().numpy()
            idx = comp_idx[0]
            mu_seq[t] = mu_flat[0, torch.arange(T), idx, 0].cpu().numpy()
            lv_seq[t] = logvar_flat[0, torch.arange(T), idx, 0].cpu().numpy()

        recon_signals[t] = x_recon
        noisy_feats[t] = f_noisy[0, :, 0].cpu().numpy()
        denoised_feats[t] = f_denoised[0, :, 0].cpu().numpy()
        # gather the chosen μ & σ for each time-step (you already do this)
        idx = comp_idx[0]  # shape [T]
        mu_chosen     = mu_flat[0, torch.arange(T), idx, 0]          # [T]
        logvar_chosen = logvar_flat[0, torch.arange(T), idx, 0]      # [T]
        std_chosen    = (0.5 * logvar_chosen).exp()                  # [T]
        eps           = torch.randn_like(std_chosen)                 # [T]

        # 1) deterministic “μ‐only” z
        z_mu = mu_chosen.unsqueeze(0).unsqueeze(-1)               # [1, T, 1]
        x_recon_mu = model.decoder(z_mu, features)[0,:,0].cpu().numpy()
        # 2) full sampled‐z (what you already have):
        x_recon_z = x_recon  # aka recon_signals[t]

        # 3) difference between them
        x_diff = x_recon_z - x_recon_mu

        # stash into dicts for plotting later
        recon_mu_signals[t]   = x_recon_mu
        recon_z_signals[t]    = x_recon_z
        recon_diff_signals[t] = x_diff

        # Row 0: signal + MSE/MAE
        ax = axes[0, col]
        x_recon = recon_signals[t]
        ax.plot(orig, '-', color='C0', label='Orig')
        ax.plot(x[sample_idx].detach().cpu().numpy(), '-', color='C0', label='Orig')
        ax.plot(x_masked[sample_idx].detach().cpu().numpy(), '-', color='C0', label='Orig')
        ax.plot(x_recon, '--', color='C1', label='Recon')
        mse = np.mean((orig - x_recon)**2)
        mae = np.mean(np.abs(orig - x_recon))
        ax.axvline(model.context_length, color='k', linestyle=':')
        ax.set_title(f"t={t}\nMSE={mse:.3f}, MAE={mae:.3f}")
        if col == 0:
            ax.legend(fontsize=6)

        # Row 1: features + MSE/MAE
        ax = axes[1, col]
        noisy = noisy_feats[t]
        deno = denoised_feats[t]
        ax.plot(orig_feat, color='C0', label='OrigFeat')
        ax.plot(noisy, '--', color='C2', label='NoisyFeat')
        ax.plot(deno, '-.', color='C3', label='DenoisedFeat')
        mse_noisy = np.mean((orig_feat - noisy)**2)
        mae_noisy = np.mean(np.abs(orig_feat - noisy))
        mse_deno = np.mean((orig_feat - deno)**2)
        mae_deno = np.mean(np.abs(orig_feat - deno))
        ax.axvline(model.context_length, color='k', linestyle=':')
        ax.set_title(f"MSE_noisy={mse_noisy:.3f}, MAE_noisy={mae_noisy:.3f}\n"
                     f"MSE_den={mse_deno:.3f}, MAE_den={mae_deno:.3f}")
        if col == 0:
            ax.legend(fontsize=6)


        # --- Row 2: μ original vs predicted ---
        ax = axes[2, col]
        mu_pred = mu_seq[t]
        ax.plot(mu_orig, color='C0', label='Orig μ')
        ax.plot(mu_pred, '--', color='C2', label='Pred μ')
        mse_mu = np.mean((mu_orig - mu_pred)**2)
        mae_mu = np.mean(np.abs(mu_orig - mu_pred))
        ax.axvline(model.context_length, color='k', linestyle=':')
        ax.set_title(f"MSE={mse_mu:.3f}, MAE={mae_mu:.3f}")
        if col==0: ax.legend(fontsize=6)

        # --- Row 3: log‐variance original vs predicted ---
        ax = axes[3, col]
        lv_pred = lv_seq[t]
        ax.plot(lv_orig, color='C0', label='Orig logσ²')
        ax.plot(lv_pred, '--', color='C3', label='Pred logσ²')
        mse_lv = np.mean((lv_orig - lv_pred)**2)
        mae_lv = np.mean(np.abs(lv_orig - lv_pred))
        ax.axvline(model.context_length, color='k', linestyle=':')
        ax.set_title(f"MSE={mse_lv:.3f}, MAE={mae_lv:.3f}")
        if col==0: ax.legend(fontsize=6)

        # Row 4: frequency spectra
        ax = axes[4, col]
        fn = np.abs(np.fft.rfft(noisy_feats[t]))
        fd = np.abs(np.fft.rfft(denoised_feats[t]))
        ax.plot(fn,      label="NoisyFreq")
        ax.plot(fd, '--',label="DenoisedFreq")
        if col == 0:
            ax.legend(fontsize=6)

        # row 5: reconstruction from μ alone
        ax = axes[5, col]
        ax.plot(recon_mu_signals[t], lw=1)
        ax.axvline(model.context_length, color='k', ls=':')
        if col==0: ax.set_ylabel("Recon μ")

        # row 6: full sampled-z reconstruction
        ax = axes[6, col]
        ax.plot(recon_z_signals[t], lw=1)
        ax.axvline(model.context_length, color='k', ls=':')
        if col==0: ax.set_ylabel("Recon z")

    plt.tight_layout()
    fig.suptitle("Diffusion Snapshots + μ/log σ² Histograms", y=1.02)

    # Save & optionally log
    out_dir = Path(model.save_dir) / "Figure_3"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"fig3_epoch{model.current_epoch:03d}_sample{sample_idx}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    try:
        import wandb
        wandb.log({"Figure_3_diffusion": wandb.Image(str(out_path))})
    except Exception:
        pass

    if dist.is_initialized():
        dist.barrier()


    return out_path

# def Figure_3_plot_diffusion(
#     model,
#     x: torch.Tensor,              # [B, T, C]
#     features: Optional[torch.Tensor],
#     device: torch.device,
#     final_step: int,
#     step_interval: int = 5,
#     sample_idx: int = 0,           # which sample to visualize
# ):
#     """
#     Generates a multi-row, multi-column figure of diffusion snapshots.
#     Rows correspond to:
#       0) Orig vs. Recon
#       1) Noisy vs. Denoised latent
#       2) Noise histogram + Gaussian fit
#       3) Freq spec Orig vs. Recon
#       4) Freq spec Noisy vs. Denoised
#     Columns are timesteps selected at `step_interval` up to `final_step`.
#     Saves to disk and logs to W&B.
#     """

#     B, T, C = x.shape
#     assert 0 <= sample_idx < B, f"sample_idx must be in [0, {B})"

#     # send everything to the right device
#     x = x.to(device)
#     x_masked = x.clone()  # [B, T, C]
#     x_masked[:,model.context_length:, :]=0.0  # [B, T-C, C] if context_length < T
#     t0 = torch.zeros(B, dtype=torch.long, device=device)
#     z_start, *_ = model.encoder(x_masked, t=t0, features=features)
#     z_start = z_start.to(device)
#     f0 = None
#     if features is not None:
#         features = features.to(device)
#         f0 = features[sample_idx:sample_idx+1]  # [1, T, F]

#     # slice out our single example
#     x0 = x[sample_idx:sample_idx+1]           # [1, T, C]
#     z0 = z_start[sample_idx:sample_idx+1]     # [1, T, C]

#     # prepare snapshots
#     steps = list(range(0, final_step-1, step_interval))
#     if steps[-1] != final_step-1:
#         steps.append(final_step-1)
#     n_cols = len(steps)
#     n_rows = 5

#     # prepare storage
#     orig_signal = x0[0, :, 0].cpu().numpy()
#     recon_signals: Dict[int, np.ndarray] = {}
#     noisy_latents: Dict[int, np.ndarray] = {}
#     denoised_latents: Dict[int, np.ndarray] = {}

#     # generate per‐step data
#     for t in steps:
#         t_tensor = torch.full((1,), t, device=device, dtype=torch.long)  # [1]

#         # 1) add noise
#         z_noisy = model.q_sample(z_start=z0, t=t_tensor)  # [1, T, C]
#         # ensure channel dim exists
#         if z_noisy.ndim == 2:
#             z_noisy = z_noisy.unsqueeze(-1)               # [1, T, 1]

#         # 2) predict & denoise
#         pred_noise = model.denoiser(z_noisy, t=t_tensor, features=f0)
#         a = extract(model.sqrt_recip_alphas, t_tensor, z_noisy.shape)
#         b = extract(model.sqrt_one_minus_alphas_cumprod, t_tensor, z_noisy.shape)
#         bet = extract(model.betas, t_tensor, z_noisy.shape)

#         z_denoised = a * (z_noisy - bet * pred_noise) / (b + 1e-8)

#         # 3) decode the *denoised* latent
#         x_recon_t = model.decoder(z_denoised, f0)[0, :, 0].cpu().numpy()   # [T]
#         # record
#         recon_signals[t]    = x_recon_t
#         noisy_latents[t]    = z_noisy[0, :, 0].cpu().numpy()
#         denoised_latents[t] = z_denoised[0, :, 0].cpu().numpy()

#     # --- now plot all rows × cols ----------------------------------------------------------------
#     fig, axes = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 3*n_rows), squeeze=False)

#     for col, t in enumerate(steps):
#         orig = orig_signal
#         recon = recon_signals[t]
#         noisy = noisy_latents[t]
#         denoised = denoised_latents[t]

#         # Row 0: orig vs recon
#         ax = axes[0,col]
#         ax.plot(orig,    label="Orig")
#         ax.plot(recon,   linestyle="--", label="Recon")
#         ax.axvline(model.context_length, color="gray", linestyle="--")
#         mse = np.mean((orig - recon)**2)
#         ax.text(0.02,0.9, f"MSE={mse:.3f}", transform=ax.transAxes, fontsize=7)
#         if col==0: ax.set_ylabel("Signal")
#         ax.set_title(f"t={t}")

#         # Row 1: noisy vs denoised latent
#         ax = axes[1,col]
#         ax.plot(noisy,      label="Noisy")
#         ax.plot(denoised,   linestyle="--", label="Denoised")
#         l2 = np.linalg.norm(noisy-denoised)/(np.linalg.norm(noisy)+1e-8)
#         ax.text(0.02,0.9, f"L2={l2:.3f}", transform=ax.transAxes, fontsize=7)
#         if col==0: ax.set_ylabel("Latent")

#         # Row 2: noise histogram
#         ax = axes[2,col]
#         noise = noisy - denoised
#         noise = np.nan_to_num(noise)
#         ax.hist(noise, bins=30, density=True, alpha=0.6)
#         mu, sd = noise.mean(), noise.std()
#         xs = np.linspace(noise.min(), noise.max(), 200)
#         ax.plot(xs, norm.pdf(xs, mu, sd), 'r-')
#         if col==0: ax.set_ylabel("Density")

#         # Row 3: freq orig vs recon
#         ax = axes[3,col]
#         fa = np.abs(np.fft.rfft(orig))
#         fb = np.abs(np.fft.rfft(recon))
#         ax.plot(fa,      label="OrigFreq")
#         ax.plot(fb, '--',label="ReconFreq")
#         sc = np.linalg.norm(fa-fb)/(np.linalg.norm(fa)+1e-8)
#         ax.text(0.02,0.9,f"SC={sc:.3f}",transform=ax.transAxes,fontsize=7)
#         if col==0: ax.set_ylabel("Mag")

#         # Row 4: freq noisy vs denoised
#         ax = axes[4,col]
#         fn = np.abs(np.fft.rfft(noisy))
#         fd = np.abs(np.fft.rfft(denoised))
#         ax.plot(fn,      label="NoisyFreq")
#         ax.plot(fd,'--', label="DenFreq")
#         sc2 = np.linalg.norm(fn-fd)/(np.linalg.norm(fn)+1e-8)
#         ax.text(0.02,0.9,f"SC={sc2:.3f}",transform=ax.transAxes,fontsize=7)
#         if col==0: ax.set_ylabel("Mag")

#         # only show legend on first column
#         if col==0:
#             for r in range(n_rows):
#                 axes[r,0].legend(fontsize=6)

#     plt.tight_layout()
#     fig.suptitle("Diffusion Snapshots", y=1.02)

#     # --- Save & log -----------------------------------------------------------------------------------------
#     save_dir = Path(model.save_dir) / "Figure_3"
#     save_dir.mkdir(parents=True, exist_ok=True)
#     out_path = save_dir / f"Figure_3_diffusion_epoch_{model.current_epoch}_sample_{sample_idx}.png"
#     fig.savefig(out_path, dpi=150)
#     # prepare save dir
#     plt.close(fig)

#     try:
#         wandb.log({"diffusion_snapshots": wandb.Image(str(out_path))})
#     except Exception as e:
#         print(f"W&B logging failed: {e}")

#     # barrier for multi‐GPU
#     if dist.is_initialized():
#         dist.barrier()

#     return out_path



def plot_autoregressive_latents(z_start, seq, final_latent, sample_idx=0, save_dir=None):
    """
    Plot the evolution of the latent representations:
      - z_start: The original latent computed by the encoder (t=0).
      - z_noisy: A representative noisy latent from one of the diffusion steps.
      - final_latent: The final stitched latent after autoregressive reverse diffusion.
      
    The function extracts the first channel (for visualization) for a given sample,
    plots them as a function of time, saves the figure if a save_dir is provided, 
    and logs it to WandB.
    
    Args:
        z_start (Tensor): Initial latent, shape [B, total_length, latent_dim].
        z_noisy (Tensor): Representative noisy latent (e.g., from the final diffusion step),
                          shape [B, total_length, latent_dim].
        final_latent (Tensor): Final stitched latent, shape [B, total_length, latent_dim].
        sample_idx (int): Which sample from the batch to plot.
        save_dir (str or Path, optional): Directory to save the figure.
        
    Returns:
        fig (matplotlib.figure.Figure): The created figure.
    """
    # 创建图像
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 绘制初始潜在表示
    ax.plot(z_start[sample_idx, :, 0].cpu().numpy(), label='Initial', color='blue')
    
    # 绘制序列
    for i, z in enumerate(seq):
        ax.plot(z[sample_idx, :, 0].cpu().numpy(), label=f'Step {i}', alpha=0.8)
    
    # 绘制最终潜在表示
    ax.plot(final_latent[sample_idx, :, 0].cpu().numpy(), label='Final', color='red')
    
    # 添加图例和标签
    ax.legend()
    ax.set_title('Autoregressive Latents')
    ax.set_xlabel('Time')
    ax.set_ylabel('Value')
    ax.grid(True)
    
    # 保存图像
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f'autoregressive_latents_{sample_idx}.png'))
    
    # 记录到wandb（如果已初始化）
    try:
        import wandb
        if wandb.run is not None:
            wandb.log({"autoregressive_latents": wandb.Image(fig)})
    except (ImportError, AttributeError):
        pass
    
    return fig


def plot_batch_and_reconstruction(batch_y, x_recon, idx,sample_idx=0, channel=-1, save_dir=None):
    """
    Plot a time series from the input (batch_y) along with its reconstruction (x_recon).
    
    Args:
        batch_y (np.ndarray): The original input array of shape [B, T, C].
        x_recon (np.ndarray): The reconstructed array of shape [B, T, C].
        sample_idx (int): Which sample in the batch to plot.
        channel (int): Which channel to plot.
        save_path (str, optional): If provided, the figure is saved to this path.
        
    Returns:
        The generated matplotlib figure.
    """
    # Extract the time axis using the number of time steps from the array.
    T = batch_y.shape[1]
    t = np.arange(T)
    
    if torch.is_tensor(batch_y):
        original_series = batch_y[sample_idx, :, channel].detach().cpu().numpy()
    else:
        original_series = batch_y[sample_idx, :, channel]

    if torch.is_tensor(x_recon):
        recon_series = x_recon[sample_idx, :, channel].detach().cpu().numpy()
    else:
        recon_series = x_recon[sample_idx, :, channel]
    
    
    # Create the plot.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, original_series, label="Original", color="blue", linewidth=2)
    ax.plot(t, recon_series, label="Reconstruction", color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Signal Value")
    ax.set_title(f"Sample {sample_idx} (Channel {channel})")
    ax.legend()
    plt.tight_layout()
    
    # Save the figure if a path is provided.
        # Save the figure to disk.
    save_dir = Path(save_dir) 
    save_dir.mkdir(parents=True, exist_ok=True)
    fig_path = save_dir / f"check_test_loader_{idx}_sample_{sample_idx}_channel_{channel}.png"
    fig.savefig(str(fig_path))
    plt.close(fig)
    
    return fig


def plot_worst_pretrain_sample(preds, trues, epoch, save_dir, mode,sample_idx=0):
    """
    Plots the diffusion forecast outputs against the ground truth and logs the figure to WandB.
    
    Args:
        preds (np.ndarray): Predicted values with shape (num_samples, prediction_length, feature_dim).
        trues (np.ndarray): Ground truth values with the same shape as preds.
        epoch (int): The current training epoch (used for figure title and filename).
        save_dir (str or Path): Directory where the figure will be saved.
        sample_idx (int): Which sample to plot (default is 0).
        
    Returns:
        fig (matplotlib.figure.Figure): The created figure.
    """
    import matplotlib.pyplot as plt
    from pathlib import Path
    import wandb
    import numpy as np
    errors = (preds[..., -1] - trues[..., -1]) ** 2            # shape (N, H)
    mse_per_sample = errors.mean(axis=1)                       # shape (N,)
    
    # Pick the sample with the largest MSE
    worst_idx = int(np.argmax(mse_per_sample))
    print(f"Sample {worst_idx} has the highest MSE = {mse_per_sample[worst_idx]:.4f}")
    sample_idx = worst_idx
    # Select the sample and feature (e.g., the last feature channel) to plot.
    true_vals = trues[sample_idx, :, -1]
    pred_vals = preds[sample_idx, :, -1]
    time_axis = np.arange(len(true_vals))

    # Create the figure.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time_axis, true_vals, label="True", color="blue", linewidth=2)
    ax.plot(time_axis, pred_vals, label="Predicted", color="red", linestyle="--", linewidth=2)
    ax.set_title(f"Diffusion Forecast - Epoch {epoch}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.legend()
    fig.tight_layout()

    # Save the figure to disk.
    save_dir = Path(save_dir) / "results"
    save_dir.mkdir(parents=True, exist_ok=True)
    fig_path = save_dir / f"pretrain_forecast_epoch_{epoch}_sample_{sample_idx}.png"
    fig.savefig(str(fig_path))
    plt.close(fig)
    # Log the saved image to WandB.
    wandb.log({f"pretrain_forecast_epoch_{epoch}": wandb.Image(str(fig_path))})
    return fig

def plot_diffusion_outputs(preds, trues, epoch, save_dir, mode,sample_idx=0):
    """
    Plots the diffusion forecast outputs against the ground truth and logs the figure to WandB.
    
    Args:
        preds (np.ndarray): Predicted values with shape (num_samples, prediction_length, feature_dim).
        trues (np.ndarray): Ground truth values with the same shape as preds.
        epoch (int): The current training epoch (used for figure title and filename).
        save_dir (str or Path): Directory where the figure will be saved.
        sample_idx (int): Which sample to plot (default is 0).
        
    Returns:
        fig (matplotlib.figure.Figure): The created figure.
    """
    import matplotlib.pyplot as plt
    from pathlib import Path
    import wandb
    import numpy as np

    # Select the sample and feature (e.g., the last feature channel) to plot.
    true_vals = trues[sample_idx, :, -1]
    pred_vals = preds[sample_idx, :, -1]
    time_axis = np.arange(len(true_vals))

    # Create the figure.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time_axis, true_vals, label="True", color="blue", linewidth=2)
    ax.plot(time_axis, pred_vals, label="Predicted", color="red", linestyle="--", linewidth=2)
    ax.set_title(f"Diffusion Forecast - Epoch {epoch}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.legend()
    fig.tight_layout()

    # Save the figure to disk.
    save_dir = Path(save_dir) / "results"
    save_dir.mkdir(parents=True, exist_ok=True)
    fig_path = save_dir / f"diffusion_{mode}_forecast_epoch_{epoch}_sample_{sample_idx}.png"
    fig.savefig(str(fig_path))
    plt.close(fig)

    # Log the saved image to WandB.
    wandb.log({f"diffusion_forecast_epoch_{epoch}": wandb.Image(str(fig_path))})
    return fig


def compare_encoder_modes(
    model,
    batch,
    save_dir,
    mask_prob=0.3,
    device='cuda'
):
    """
    Encodes under full vs. masked inputs, selects the sample with the largest
    MSE in z between the two modes, plots & saves histograms + scatter for that
    worst sample, and logs them to wandb.
    
    Returns the `worst_idx` and the raw tensors for further analysis.
    """
    # Prepare save directory
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Move model & data to device
    model = model.to(device)
    x, _, features = model._extract_features(batch)
    x = x.to(device)
    features = features.to(device) if features is not None else None
    if len(x.shape) == 3:
        B, L, C = x.shape
    else:
        x.squeezed(2)
        B, L, C = x.shape
    # common time index tensor
    t0 = torch.zeros(B, dtype=torch.long, device=device)

    # 1) Full encoding
    with torch.no_grad():
        out_full = model.encoder(x, t=t0, features=features)
    if model.mode == 'Gaussian':
        z_full, mu_full, logvar_full = out_full
        pi_full, comp_idx_full = None, None
    else:
        z_full, pi_full, mu_full, logvar_full, comp_idx_full = out_full

    # 2) Masked encoding
    x_mask = x.clone()
    mask_indices = torch.rand(B, device=device) < mask_prob
    if mask_indices.any():
        x_mask[mask_indices, -model.prediction_length:, :] = 0.0
    with torch.no_grad():
        out_mask = model.encoder(x_mask, t=t0, features=features)
    if model.mode == 'Gaussian':
        z_mask, mu_mask, logvar_mask = out_mask
        pi_mask, comp_idx_mask = None, None
    else:
        z_mask, pi_mask, mu_mask, logvar_mask, comp_idx_mask = out_mask

    # 3) Find worst sample by MSE on z
    #  average over all latent dims and time positions
    mse_per_sample = ((z_full - z_mask) ** 2).mean(dim=[1,2]).cpu()
    worst_idx = int(mse_per_sample.argmax().item())

    # select that worst sample
    z0_f, z0_m = z_full[worst_idx], z_mask[worst_idx]
    mu_f, mu_m = mu_full[worst_idx], mu_mask[worst_idx]
    lv_f, lv_m = logvar_full[worst_idx], logvar_mask[worst_idx]
    if pi_full is not None:
        pi_f, pi_m = pi_full[worst_idx], pi_mask[worst_idx]
        comp_f, comp_m = comp_idx_full[worst_idx], comp_idx_mask[worst_idx]

    # plotting helper
    def plot_hist(ax, v_full, v_mask, name, bins=50):
        ax.hist(v_full.flatten().cpu().numpy(), bins=bins, alpha=0.6, label='full')
        ax.hist(v_mask.flatten().cpu().numpy(), bins=bins, alpha=0.6, label='mask')
        ax.set_title(name)
        ax.legend()

    # 4) Histograms
    n_plots = 4 + (2 if pi_full is not None else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(4*n_plots, 4))
    plot_hist(axes[0], z0_f, z0_m, 'z')
    idx = 1
    if pi_full is not None:
        plot_hist(axes[1], pi_f, pi_m, 'pi')
        plot_hist(axes[2], comp_f.unsqueeze(-1).float(), comp_m.unsqueeze(-1).float(), 'comp_idx')
        idx = 3
    plot_hist(axes[idx], mu_f, mu_m, 'mu')
    plot_hist(axes[idx+1], lv_f, lv_m, 'log_var')

    plt.tight_layout()
    hist_path = save_dir / f"encoder_hist_worst{worst_idx}.png"
    fig.savefig(hist_path, bbox_inches='tight')
    plt.close(fig)

    # 5) Scatter of z dim‑0
    fig2, ax2 = plt.subplots(figsize=(5,5))
    ax2.scatter(z0_f[:,0].cpu(), z0_m[:,0].cpu(), alpha=0.5)
    mn = min(z0_f[:,0].min(), z0_m[:,0].min()).cpu()
    mx = max(z0_f[:,0].max(), z0_m[:,0].max()).cpu()
    ax2.plot([mn, mx], [mn, mx], 'r--')
    ax2.set_xlabel('z_full (dim 0)')
    ax2.set_ylabel('z_mask (dim 0)')
    ax2.set_title(f'Scatter Worst Sample {worst_idx}')
    scatter_path = save_dir / f"encoder_scatter_worst{worst_idx}.png"
    fig2.savefig(scatter_path, bbox_inches='tight')
    plt.close(fig2)

    # 6) Log to WandB
    wandb.log({
        "encoder_hist_worst": wandb.Image(str(hist_path)),
        "encoder_scatter_worst": wandb.Image(str(scatter_path)),
        "worst_sample_idx": worst_idx,
        "worst_sample_mse": mse_per_sample[worst_idx].item()
    })

    return {
        'worst_idx': worst_idx,
        'z_full': z_full, 'z_mask': z_mask,
        'pi_full': pi_full, 'pi_mask': pi_mask,
        'mu_full': mu_full, 'mu_mask': mu_mask,
        'logvar_full': logvar_full, 'logvar_mask': logvar_mask,
        'comp_full': comp_idx_full, 'comp_mask': comp_idx_mask,
    }

def animate_diffusion_evolution(model, x, batch, t, features=None, save_dir=None, sample_idx=0):
    """
    Animate the evolution of the diffusion process over model.timesteps.
    The animation displays four subplots:
    1. Reconstruction: Original input (background, gray) and the evolving reconstruction (royalblue).
    2. Latent Evolution: Original latent (background, gray) and the evolving noisy latent (mediumseagreen).
    3. Noise Distribution: A histogram of a baseline noise sample with a vertical red line showing the current latent value.
    4. Latent Signals: Original latent (background, gray dashed) plus evolving noisy latent (darkorange) and denoised latent (forestgreen).
    The animation is saved as an MP4 and logged to wandb.
    
    Args:
        x (torch.Tensor): Input batch [B, T, input_dim].
        t (torch.Tensor): Time tensor (not directly used since we compute t dynamically).
        features (torch.Tensor, optional): Additional features.
        sample_idx (int): Which sample to visualize.
        
    Returns:
        ani (FuncAnimation): The matplotlib animation object.
    """
    device = next(model.encoder.parameters()).device
    B, T, C = x.shape
    num_steps = model.timesteps
    t_index = model.timesteps - 1
    T = model.timesteps

    # Containers for the evolving signals.
    recon_sequence = []          # Decoded reconstructions.
    noisy_latent_sequence = []   # Noisy latent (first channel).
    denoised_latent_sequence = []  # Denoised latent (first channel).
    batch_sample = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            batch_sample[key] = value[sample_idx].detach().cpu().numpy()
        else:
            batch_sample[key] = value[sample_idx] if isinstance(value, (list, tuple)) else value
    item_id = batch_sample.get("item_id", f"item_{batch_sample.get('start', 'unknown')}")
    save_dir = Path(save_dir) / "visualizations"
    save_dir.mkdir(parents=True, exist_ok=True)

    past_idx_dict = batch_sample.get("past_indices")
    future_idx_dict = batch_sample.get("future_indices")
    if past_idx_dict is None or future_idx_dict is None:
        print("Index fields are missing!")
        return
    full_series = model.full_series_dict.get(item_id)
    if full_series is None:
        print(f"Warning: No full series found for item_id: {item_id}")
        return
    # Background signals.
    x_original = x[sample_idx, :, 0].detach().cpu().numpy()
    if model.mode == 'Gaussian':
        z_start, mu, log_var = model.encoder(x, t=t, features=features)
    else:
        z_start, pi, mu, log_var, comp_idx = model.encoder(x, t=t, features=features)      
    # if model.mode == 'Gaussian':
    #     latent_noise = (z_start - mu) / torch.exp(0.5 * log_var)
    # else:
    #     chosen_mu = torch.gather(mu, 2, comp_idx).squeeze(2)
    #     std_full = torch.exp(0.5 * log_var)
    #     chosen_std = torch.gather(std_full, 2, comp_idx).squeeze(2)
    #     latent_noise = (z_start - chosen_mu) / chosen_std



    total_length =  model.prediction_length
    # Compute L (state slice length) and overlap.
    L_float = (total_length) / (T-1)  # state slice length as float
    L = int(round(L_float))
    # Loop over all diffusion steps to simulate evolution.
    
    
    if model.diffusion_mode=="autoregressive":
        for cur_t in range(model.timesteps):
            current_mask = torch.zeros_like(z_start, device=device)
            # New mask indices: incorporate the context window.
            mask_end = cur_t * (L)
            if mask_end > total_length:
                mask_end = total_length
            current_mask[:, :mask_end, :] = 1.0
            t_cur = torch.full((B,), cur_t, device=device, dtype=torch.long)
            z_noisy = model.q_sample_autoregressive(z_start=z_start, t=t_cur)
            #z_noisy = model.q_sample_dirchelet(z_start, t_cur, pi, mu, log_var)
            # Denoise.
            if features is not None:
                current_features = features #* current_mask
                cur_feat = current_features[sample_idx].unsqueeze(0)
            else:
                current_features = features
                cur_feat = None
            predicted_noise = model.denoiser(z_noisy, t=t_cur, features=current_features)
            sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_cur, z_start.shape)
            betas_t = extract(model.betas, t_cur, z_start.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(model.sqrt_one_minus_alphas_cumprod, t_cur, z_start.shape)
            z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / sqrt_one_minus_alphas_cumprod_t
            # Decode reconstruction.
            z_dec = z_denoised[sample_idx].detach()
            if z_dec.dim() == 1:
                z_dec = z_dec.unsqueeze(-1)
            z_dec = z_dec.unsqueeze(0)
            x_recon_current = model.decoder(z_dec, cur_feat)
            recon_sample = x_recon_current[0, :, 0].detach().cpu().numpy()
            recon_sequence.append(recon_sample)

            # Save noisy and denoised latent signals (first channel).
            noisy_latent = z_noisy[sample_idx, :, 0].detach().cpu().numpy()
            denoised_latent = z_denoised[sample_idx, :, 0].detach().cpu().numpy()
            noisy_latent_sequence.append(noisy_latent)
            denoised_latent_sequence.append(denoised_latent)
    elif model.diffusion_mode=="traditional":
        for cur_t in range(model.timesteps):
            t_cur = torch.full((B,), cur_t, device=device, dtype=torch.long)
            z_noisy = model.q_sample(z_start=z_start, t=t_cur)
            # Denoise.
            if features is not None:
                current_features = features #* current_mask
                cur_feat = current_features[sample_idx].unsqueeze(0)
            else:
                current_features = features
                cur_feat = None
            predicted_noise = model.denoiser(z_noisy, t=t_cur, features=features)
            sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_cur, z_start.shape)
            betas_t = extract(model.betas, t_cur, z_start.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(model.sqrt_one_minus_alphas_cumprod, t_cur, z_start.shape)
            z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / sqrt_one_minus_alphas_cumprod_t
            # Decode reconstruction.
            z_dec = z_denoised[sample_idx].detach()
            if z_dec.dim() == 1:
                z_dec = z_dec.unsqueeze(-1)
            z_dec = z_dec.unsqueeze(0)
            x_recon_current = model.decoder(z_dec, cur_feat)
            recon_sample = x_recon_current[0, :, 0].detach().cpu().numpy()
            recon_sequence.append(recon_sample)

            # Save noisy and denoised latent signals (first channel).
            noisy_latent = z_noisy[sample_idx, :, 0].detach().cpu().numpy()
            denoised_latent = z_denoised[sample_idx, :, 0].detach().cpu().numpy()
            noisy_latent_sequence.append(noisy_latent)
            denoised_latent_sequence.append(denoised_latent)
    #noisy_latent_sequence = noisy_latent_sequence[::-1]
    original_latent = z_start[sample_idx, :, 0].detach().cpu().numpy()
    x_sample = x[sample_idx, :, 0].detach().cpu().numpy()
    time_axis = np.arange(len(recon_sequence[0]))
    z_rand_hist = np.random.randn(1000)
    ref_idx = T // 2
    # Create figure with 1x4 subplots.
    fig, axs = plt.subplots(1, 6, figsize=(32, 6))
    # Subplot 4: Frequency Spectrum for Noisy Latent
    def update_freq_spectrum(frame):
        axs[4].clear()
        plot_frequency_spectrum(x_sample, axs[4], color="purple", label="Original")
        plot_frequency_spectrum(recon_sequence[frame], axs[4], color="darkorange", label="Noisy Latent")
        axs[4].set_title(f"Frequency Spectrum (Noisy Latent) at t={frame}")
    
    # Subplot 5: Frequency Spectrum for Denoised Latent
    def update_freq_spectrum_denoised(frame):
        axs[5].clear()
        plot_frequency_spectrum(noisy_latent_sequence[frame], axs[5], color="purple", label="Original")
        plot_frequency_spectrum(denoised_latent_sequence[frame], axs[5], color="forestgreen", label="Denoised Latent")
        axs[5].set_title(f"Frequency Spectrum (Denoised Latent) at t={frame}")


    def init():
        line_recon.set_data([], [])
        line_latent.set_data([], [])
        vline.set_xdata([noisy_latent_sequence[0][ref_idx]])
        line_noisy.set_data([], [])
        line_denoised.set_data([], [])
        for ax in axs:
            title_base = ax.get_title().split(" (t=")[0]
            ax.set_title(f"{title_base} (t=0)")
        return line_recon, line_latent, vline, line_noisy, line_denoised

    def update(frame):
        # Update Subplot 0: Reconstruction.
        line_recon.set_data(time_axis, recon_sequence[frame])
        axs[0].set_title(f"Reconstruction (t={frame})")
        # Update Subplot 1: Noisy Latent evolution.
        line_latent.set_data(time_axis, noisy_latent_sequence[frame])
        axs[1].set_title(f"Noisy Latent (t={frame})")
        # Update Subplot 2: Noise Distribution vertical line.
        current_val = noisy_latent_sequence[frame][ref_idx]
        vline.set_xdata([current_val])
        axs[2].set_title(f"Noise Dist. (t={frame})")
        # Update Subplot 3: Latent Signals.
        line_noisy.set_data(time_axis, noisy_latent_sequence[frame])
        line_denoised.set_data(time_axis, denoised_latent_sequence[frame])
        combined = np.concatenate([noisy_latent_sequence[frame], denoised_latent_sequence[frame]])
        y_min = np.min(combined)
        y_max = np.max(combined)
        margin = 0.1 * (y_max - y_min) if (y_max - y_min) > 0 else 1.0
        axs[3].set_ylim(y_min - margin, y_max + margin)
        axs[3].set_title(f"Latent Signals (t={frame})")
        update_freq_spectrum(frame)
        update_freq_spectrum_denoised(frame)
        return line_recon, line_latent, vline, line_noisy, line_denoised

    # Subplot 0: Reconstruction.
    axs[0].plot(time_axis, x_original, color="gray", lw=2, label="Original Input")
    axs[0].axvline(model.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
    line_recon, = axs[0].plot(time_axis, recon_sequence[0], color="royalblue", lw=2, alpha=0.8, label="Reconstruction")
    axs[0].set_xlabel("Time Step")
    axs[0].set_ylabel("Signal Value")
    axs[0].set_title("Reconstruction (t=0)")
    axs[0].legend(fontsize="small")

    # Subplot 1: Latent Evolution.
    axs[1].plot(time_axis, original_latent, color="gray", lw=2, label="Original Latent")
    axs[1].axvline(model.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
    line_latent, = axs[1].plot(time_axis, noisy_latent_sequence[0], color="mediumseagreen", lw=2, alpha=0.8, label="Noisy Latent")
    axs[1].set_xlabel("Time Step")
    axs[1].set_ylabel("Latent Value")
    axs[1].set_title("Noisy Latent (t=0)")
    axs[1].legend(fontsize="small")

    # Subplot 2: Noise Distribution.
    # First, plot histogram as you already have
    axs[2].hist(z_rand_hist, bins=30, density=True, color="lightgray", alpha=0.7, label="Noise Distribution")


    # Assuming 1D latent_dim for clarity
    latent_dim = 0  

    # Extract parameters for sample_idx at timestep 0
    mu_t0 = mu[sample_idx, 0].detach().cpu().numpy()          # shape: [num_components, latent_dim]
    std_t0 = torch.exp(0.5 * log_var[sample_idx, 0]).detach().cpu().numpy()  # shape: [num_components, latent_dim]
    pi_t0 = pi[sample_idx, 0].detach().cpu().numpy()          # shape: [num_components]

    x_vals = np.linspace(-5, 5, 500)  # Adjust range if needed

    # Plot each Gaussian component individually
    for comp_idx in range(len(pi_t0)):
        component_pdf = pi_t0[comp_idx] * norm.pdf(
            x_vals, 
            mu_t0[comp_idx, latent_dim], 
            std_t0[comp_idx, latent_dim]
        )
        axs[2].plot(
            x_vals, 
            component_pdf, 
            linewidth=1.5,
            label=f"Component {comp_idx} (π={pi_t0[comp_idx]:.2f})"
        )

    # Plot combined PDF clearly (weighted sum of all components)
    combined_pdf = np.sum([
        pi_t0[comp_idx] * norm.pdf(
            x_vals, 
            mu_t0[comp_idx, latent_dim], 
            std_t0[comp_idx, latent_dim]
        ) for comp_idx in range(len(pi_t0))
    ], axis=0)

    axs[2].plot(x_vals, combined_pdf, color='blue', linewidth=2, linestyle='--', label="Combined PDF")

    # Add vertical line for current latent
    init_val = noisy_latent_sequence[0][ref_idx]
    vline = axs[2].axvline(x=init_val, color="red", lw=2, label="Current Latent")

    # Finalize subplot 2
    axs[2].set_xlabel("Latent Value")
    axs[2].set_ylabel("Density")
    axs[2].set_title("Latent Distribution with Model PDF (t=0)")
    axs[2].legend(fontsize="small")

    # Subplot 3: Latent Signals.
    # Background: plot the original latent as a dashed gray line.
    axs[3].plot(time_axis, original_latent, color="gray", lw=2, linestyle="--", label="Original Latent")
    line_noisy, = axs[3].plot(time_axis, noisy_latent_sequence[0], color="darkorange", lw=2, alpha=0.8, label="Noisy Latent")
    line_denoised, = axs[3].plot(time_axis, denoised_latent_sequence[0], color="forestgreen", lw=2, alpha=0.8, label="Denoised Latent")
    axs[3].set_xlabel("Time Step")
    axs[3].set_ylabel("Latent Value")
    axs[3].set_title("Latent Signals (t=0)")
    axs[3].legend(fontsize="small")


    x_recon_current = model.decoder(z_dec, cur_feat)
    x_recon_current = x_recon_current.detach().cpu().numpy()
    x_recon_current = x_recon_current[0, :, 0]
    plot_frequency_spectrum(x_sample, axs[4], color="purple", label="origin")
    plot_frequency_spectrum(x_recon_current, axs[4], color="darkorange", label="recon")
    axs[4].legend()

    # Subplot 6: Additional Frequency Spectrum or Plot (optional)
    plot_frequency_spectrum(noisy_latent_sequence[0], axs[5], color="darkorange", label="Noisy")
    plot_frequency_spectrum(denoised_latent_sequence[0], axs[5], color="forestgreen", label="recon")
    axs[5].legend()

    fig.suptitle(f"Diffusion Meta Plot for item {item_id} at t={t_index} (epoch {model.current_epoch})")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save the plot
    meta_plot_path = save_dir / f"meta_diffusion_epoch_{model.current_epoch:04d}_t_{t_index}.png"
    fig.savefig(str(meta_plot_path))
    plt.close(fig)





    ani = animation.FuncAnimation(fig, update, init_func=init, frames=num_steps, interval=200, blit=True)
    # Save the animation as an MP4 file
    video_path = Path(save_dir) / "visualizations" / f"diffusion_evolution_epoch_{model.current_epoch}_sample_{sample_idx}.gif"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(str(video_path), writer="ffmpeg", dpi=150)
    plt.close(fig)
    wandb.log({f"diffusion_evolution_sample_{sample_idx}": wandb.Video(str(video_path), caption=f"Diffusion evolution at epoch {model.current_epoch}")})


    # def diffusion_training_step(model, data, idx):
    #     """
    #     Diffusion training stage for forecasting:
    #     - Freeze the encoder/decoder.
    #     - Extract features and run the encoder.
    #     - Add noise only to the forecast portion (i.e. indices [context_length:context_length+prediction_length])
    #     - Compute the diffusion loss (using p_losses_forecast) on only the forecast part.
    #     - Optionally, visualize the noise interpolation.
    #     - Return the loss.
    #     """
    #     # Freeze encoder and decoder parameters.
    #     model.freeze_encoder_decoder()

    #     # Extract features (x shape: [B, T, ...] with T = context_length + prediction_length).
    #     x, _, features = model._extract_features(data)
    #     device = next(model.encoder.parameters()).device

    #     # Sample a time step for the diffusion process.
    #     # (t can be different per sample; here we sample one per batch.)
    #     t = torch.randint(0, model.timesteps, (x.shape[0],), device=device).long()

    #     # Run the encoder to get latent representations.
    #     if model.mode == 'Gaussian':
    #         z_start, mu, log_var = model.encoder(x, t=t, features=features)
    #     else:
    #         z_start, pi, mu, log_var, comp_idx = model.encoder(x, t=t, features=features)

    #     # Get latent shape and forecast parameters.
    #     B, T, latent_dim = z_start.shape
    #     context_length, prediction_length = model.context_length, model.prediction_length

    #     # Compute standard deviation (and expected_std if using a mixture).
    #     std = torch.exp(0.5 * log_var)  # shape: [B, T, ...]
    #     if model.mode != 'Gaussian':
    #         expected_std = (pi.unsqueeze(-1) * std).sum(dim=2)  # [B, T, latent_dim]
    #     else:
    #         expected_std = std

    #     # Create a noise schedule (for example, linearly decaying over timesteps).
    #     noise_schedule = (1 - t.float() / model.timesteps).unsqueeze(1).unsqueeze(2)  # shape: [B, 1, 1]

    #     # Create a noise tensor that is zero for the context and random for the forecast part.
    #     noise = torch.zeros_like(z_start)
    #     # For indices corresponding to the forecast portion, sample random noise.
    #     noise[:, context_length:, :] = torch.randn(B, prediction_length, latent_dim, device=device)
    #     # Scale the noise according to the expected standard deviation and schedule.
    #     noise = noise * expected_std * noise_schedule

    #     # Compute the diffusion loss (only applied to the forecast portion) via your p_losses_forecast function.
    #     elbo_loss, zt, noise = model.p_losses_forecast(z_start, t, features, noise, loss_type="l2")
    #     model.log("diffusion_loss", elbo_loss)

    #     # Optionally, every few epochs, produce noise interpolation animations.
    #     if model.current_epoch % 5 == 0 and idx == 0:
    #         ani_random = model.animate_noise_interpolation(x, t, features=features, sample_idx=0, num_steps=6, baseline_mode="random")
    #         ani_chosen = model.animate_noise_interpolation(x, t, features=features, sample_idx=0, num_steps=6, baseline_mode="chosen")

    #     return {"loss": elbo_loss, "elbo_loss": elbo_loss}


def plot_frequency_spectrum(signal, ax, color, label):
    fft_signal = np.fft.fft(signal)
    fft_input_shift = np.fft.fftshift(fft_signal)
    magnitude_input = np.abs(fft_input_shift)
    
    fft_freq = np.fft.fftfreq(len(signal))
    ax.plot(np.log1p(magnitude_input), color=color, label=label)
    ax.set_title(f"Frequency Spectrum")
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Amplitude")
        # 对 x_sample 进行 FFT
        # 在 subplot2 中绘制对数幅度谱对比图
# def plot_latent_distributions(ax, mu, log_var, sample_idx=0, mask_components=None):
#     """
#     Plot latent distribution histograms (for μ and log_var) on the given axis, 
#     for all components except those specified in mask_components.
    
#     Args:
#         ax (matplotlib.axes.Axes): The axis to plot on.
#         mu (torch.Tensor): The μ tensor from the encoder, assumed shape [B, T, num_components, latent_dim].
#         log_var (torch.Tensor): The log variance tensor, same shape as mu.
#         sample_idx (int): Which sample in the batch to use.
#         mask_components (list, optional): List of component indices to mask (ignore). 
#             The function plots the distributions for the remaining (unmasked) components.
#     """
#     num_components = mu.shape[2]
#     if mask_components is None:
#         # If no mask is provided, plot all components.
#         unmasked_components = list(range(num_components))
#     else:
#         unmasked_components = [i for i in range(num_components) if i not in mask_components]
    
#     if len(unmasked_components) == 0:
#         ax.text(0.5, 0.5, "No unmasked components", horizontalalignment='center', verticalalignment='center')
#         return

#     # Use a colormap to assign distinct colors to each unmasked component.
#     cmap = plt.cm.get_cmap('viridis', num_components)
    
#     for idx, comp in enumerate(mask_components):
#         # Extract μ and log_var for this component, flatten over time and latent dimensions.
#         mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
#         log_var_comp = log_var[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
#         color = cmap(comp)
#         ax.hist(mu_comp, bins=20, alpha=0.8, color=color, label=f"μ comp {comp}")
#         ax.hist(log_var_comp, bins=20, alpha=0.3, color=color, label=f"log_var comp {comp}")
        
#     ax.set_title("Unmasked Latent Distribution")
#     ax.legend()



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