# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Callable, Tuple
from functools import partial

import numpy as np
import torch

import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend


import numpy as np

from sklearn.decomposition import PCA
from pathlib import Path

def grad_fn(fn, x):
    x.requires_grad_(True)
    return torch.autograd.grad(fn(x), x)[0]


@torch.no_grad()
def langevin_dynamics(
    z0: torch.Tensor,
    energy_func: Callable = None,
    score_func: Callable = None,
    step_size: float = 0.1,
    noise_scale: float = 0.1,
    n_steps: int = 1,
):
    """Overdamped Langevin dynamics.

    Parameters
    ----------
    z0
        Initial guess.
    energy_func, optional
        Energy function, only one of energy function or score function
        must be specified, by default None
    score_func, optional
        Score function, only one of energy function or score function
        must be specified, by default None
    step_size, optional
        Step size, by default 0.1
    noise_scale, optional
        Scale for Brownian noise, by default 0.1
    n_steps, optional
        Number of Langevin steps, by default 1

    Returns
    -------
        Updated point.
    """
    assert energy_func is not None or score_func is not None
    z = z0
    sqrt_2eta = torch.sqrt(2 * torch.tensor(step_size))
    for _ in range(n_steps):
        if energy_func is not None:
            with torch.enable_grad():
                z.requires_grad_(True)
                Ez = energy_func(z)
                v = -torch.autograd.grad(Ez, z)[0]
        else:
            v = score_func(z)
        z = (
            z.detach()
            + step_size * v
            + sqrt_2eta * noise_scale * torch.randn_like(z)
        )
    return z


@torch.enable_grad()
def leapfrog(
    xt: torch.Tensor,
    pt: torch.Tensor,
    dynamics_p: Callable[[torch.Tensor], torch.Tensor],
    mass: float,
    h: float,
    n_steps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Leapfrong integrator.

    Parameters
    ----------
    xt
        Position.
    pt
        Momentum.
    dynamics_p
        Dynamics function for momentum
    mass
        Mass of particle
    h
        Step size
    n_steps
        Number of leapfrog integration steps

    Returns
    -------
        Updated position and momentum.
    """
    for _ in range(n_steps):
        pt = pt - (h / 2) * dynamics_p(xt)
        xt = xt + h * pt / mass
        pt = pt - (h / 2) * dynamics_p(xt)
        xt, pt = xt.detach(), pt.detach()

    return xt, pt


@torch.no_grad()
def hmc(
    x0: torch.Tensor,
    energy_func: Callable[[torch.Tensor], torch.Tensor],
    step_size: float,
    mass: float,
    n_leapfrog_steps: int = 10,
    n_steps: int = 100,
) -> torch.Tensor:
    """Hamiltonian Monte Carlo.

    Parameters
    ----------
    x0
        Initial guess of shape [B, T, C].
    energy_func
        Energy function E: [B, T, C] -> []
    step_size
        Step size.
    mass
        Mass of particle.
    n_leapfrog_steps, optional
        Number of leapfrog integration steps, by default 10
    n_steps, optional
        Number of HMC steps, by default 100

    Returns
    -------
        Updated tensor of shape [B, T, C].
    """
    potential_energy_func = energy_func
    batch_size, length, ch = x0.shape

    drift_func = partial(grad_fn, potential_energy_func)
    xt = x0
    for _ in range(n_steps):
        pt = np.sqrt(mass) * torch.randn_like(xt)
        xt_prop, pt_prop = leapfrog(
            xt, pt, drift_func, mass, step_size, n_leapfrog_steps
        )
        xt = xt_prop

    return xt


def linear_midpoint_em_step(
    zt: torch.Tensor, coeff: float, h: float, sigma: float
):
    """Midpoint Euler-Maruyama step."""
    eta = torch.randn_like(zt)
    ztp1 = zt - h * coeff * zt / 2 + np.sqrt(h) * sigma * eta
    ztp1 = ztp1 / (1 + h * coeff / 2)
    return ztp1.detach()


@torch.no_grad()
def udld(
    x0: torch.Tensor,
    potential_energy_func: Callable[[torch.Tensor], torch.Tensor],
    step_size: float,
    friction: float,
    mass: float,
    n_leapfrog_steps: int = 1,
    n_steps: int = 100,
) -> torch.Tensor:
    """Underdamped Langevin dynamics.

    Parameters
    ----------
    x0
        Initial guess of shape [B, T, C]
    potential_energy_func
        Energy function E: [B, T, C] -> []
    step_size
        Step size
    friction
        Friction coefficient
    mass
        Mass of the particle
    n_leapfrog_steps, optional
        Number of leapfrog integration steps, by default 1
    n_steps, optional
        Number of UDLD steps, by default 100

    Returns
    -------
         Updated tensor of shape [B, T, C].
    """
    batch_size, length, ch = x0.shape
    xt = x0
    drift_func = partial(grad_fn, potential_energy_func)

    pt = np.sqrt(mass) * torch.randn_like(xt)

    coeff = friction / mass
    sigma = np.sqrt(2 * friction)
    for _ in range(n_steps):
        pt = linear_midpoint_em_step(pt, coeff, step_size / 2, sigma)
        xt_prop, pt_prop = leapfrog(
            xt, pt, drift_func, mass, step_size, n_leapfrog_steps
        )
        xt, pt = xt_prop, pt_prop
        pt = linear_midpoint_em_step(pt, coeff, step_size / 2, sigma)

    return xt




import torch
import torch.nn.functional as F

def compute_latent_scale(
    model,
    data_loader,
    device=None,
    max_batches=5,
):
    """
    Go through a few batches of data, encode each batch into latent z,
    and compute the overall standard deviation across all latents.
    This yields a 'global' latent noise scale.

    :param model: your `god_dynamight` model with an encoder
    :param data_loader: DataLoader providing (dict) batches
    :param device: device to move data
    :param max_batches: limit #batches for speed
    :return: a scalar float representing typical latent std
    """
    if device is None:
        device = next(model.encoder.parameters()).device

    zs = []
    total_count = 0

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if i >= max_batches:
                break
            
            # Move to device
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            # Extract inputs
            x, _, features = model._extract_features(batch)
            if features is not None:
                features = features.to(device)

            # Just pick t=0 or some fixed t
            t = torch.zeros(x.shape[0], dtype=torch.long, device=device)
            
            # Encode
            z = model.encoder(x, t, features)  # shape [B, L, C] or similar
            zs.append(z.detach())

    # Concatenate all latents
    zs_cat = torch.cat(zs, dim=0)  # e.g. [N, L, C]
    
    # Flatten out time/channel if you want a single global scale:
    # shape could be [N*L*C], then compute std
    latent_std = zs_cat.float().reshape(-1).std(unbiased=True).item()

    return latent_std


def sample_latent_noise(model, shape, latent_scale=1.0, device=None):
    """
    Create a random noise tensor in 'latent space' that roughly matches
    your measured latent scale.
    :param model: your `god_dynamight` model
    :param shape: shape e.g. (B, L, C) matching typical latents
    :param latent_scale: how large the latent noise is
    :param device: device
    :return: random noise with given shape & scale
    """
    if device is None:
        device = next(model.encoder.parameters()).device

    
    # Basic gaussian noise in latent space
    noise = torch.randn(shape, device=device) * latent_scale
    
    
    return noise




def explore_latent_noise(
    model,
    data_loader,
    device=None,
    max_batches=1,
    pca_components=2,
    save_dir="./latent_exploration",
    num_plot_examples=3,
    noise_injection_scale=0.5,  # Scale for noise injection
    noise_scale=1.0,  # Scale for random noise
):
    """
    Modified function to include noise-injected latents and shallow noisy reconstructions.

    :param model: Your god_dynamight model with encoder/decoder
    :param data_loader: A DataLoader returning dict-like batches
    :param device: torch device (CPU/GPU)
    :param max_batches: Limit how many batches we examine
    :param pca_components: for PCA dims
    :param save_dir: path to save plots
    :param num_plot_examples: how many samples to visually reconstruct
    :param noise_injection_scale: Scale for injecting noise into original latents
    """
    if device is None:
        device = next(model.encoder.parameters()).device
    save_dir = Path(save_dir) / "latent_exploration"
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    real_latents = []
    noise_latents = []
    injected_latents = []  # New noise-injected latents

    real_recons = []
    noise_recons = []
    injected_recons = []  # Reconstructions from noise-injected latents
    original_xs = []

    with torch.no_grad():
        batch_count = 0
        for batch in data_loader:
            if batch_count >= max_batches:
                break
            batch_count += 1
            
            # Move items to device
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # Extract x & features
            x, _, features = model._extract_features(batch)
            if features is not None:
                features = features.to(device)

            # Suppose t=0 for demonstration
            t = torch.zeros(x.shape[0], dtype=torch.long, device=device)

            # Encode
            z = model.encoder(x, t, features=features)  # shape e.g. [B, L, C] or [B,L]

            # Generate random latent noise of same shape
            noise_z = noise_scale* torch.randn_like(z, device=device)  # shape same as z

            noise_z = model.encoder(noise_z, t, features=features)
            # Inject noise into original latents
            injected_z = z + noise_injection_scale * noise_z

            # Decode real latents
            recon_real = model.decoder(z, features)

            # Decode noise latents
            recon_noise = model.decoder(noise_z, features)

            # Decode noise-injected latents
            recon_injected = model.decoder(injected_z, features)

            noise_latents.append(noise_z.detach().clone().cpu())
            real_latents.append(z.detach().clone().cpu())
            injected_latents.append(injected_z.detach().clone().cpu())

            real_recons.append(recon_real.detach().clone().cpu())
            noise_recons.append(recon_noise.detach().clone().cpu())
            injected_recons.append(recon_injected.detach().clone().cpu())

            original_xs.append(x.detach().clone().cpu())

    # Concatenate
    real_latents = torch.cat(real_latents, dim=0)
    noise_latents = torch.cat(noise_latents, dim=0)
    injected_latents = torch.cat(injected_latents, dim=0)

    real_recons = torch.cat(real_recons, dim=0)
    noise_recons = torch.cat(noise_recons, dim=0)
    injected_recons = torch.cat(injected_recons, dim=0)

    original_xs = torch.cat(original_xs, dim=0)

    # Flatten latents for PCA
    def flatten_latents(z):
        return z.reshape(z.shape[0], -1)

    real_flat = flatten_latents(real_latents)
    noise_flat = flatten_latents(noise_latents)
    injected_flat = flatten_latents(injected_latents)

    # Combine for PCA
    combined = torch.cat([real_flat, noise_flat, injected_flat], dim=0).numpy()  # shape [3N, D]
    group_labels = np.array([0]*len(real_flat) + [1]*len(noise_flat) + [2]*len(injected_flat))  # 0=real, 1=noise, 2=injected

    # Fit PCA
    pca = PCA(n_components=pca_components)
    coords = pca.fit_transform(combined)  # shape [3N, pca_components]

    # Plot PCA scatter
    plt.figure(figsize=(6, 5))
    plt.title("Latent PCA: Real (blue) vs. input noise (red)")
    plt.scatter(coords[group_labels==0, 0], coords[group_labels==0, 1], color="blue", label="Real")
    plt.scatter(coords[group_labels==1, 0], coords[group_labels==1, 1], color="red", alpha=0.2, label="Noise")  # Shallow color
    plt.scatter(coords[group_labels==2, 0], coords[group_labels==2, 1], color="green",alpha=0.2, label="Injected")
    plt.legend()
    pca_plot = os.path.join(save_dir, f"pca_latent_real_vs_noise_injected_scale_{noise_scale}.png")
    plt.savefig(pca_plot)
    plt.close()
    print(f"Saved latent PCA scatter to {pca_plot}")

    # Plot a few reconstructions side-by-side
    for idx in range(min(num_plot_examples, len(original_xs))):
        orig_vals = original_xs[idx].numpy()
        real_rec_vals = real_recons[idx].numpy()
        noise_rec_vals = noise_recons[idx].numpy()
        injected_rec_vals = injected_recons[idx].numpy()

        if orig_vals.ndim > 1:
            orig_vals = orig_vals.reshape(-1)
            real_rec_vals = real_rec_vals.reshape(-1)
            noise_rec_vals = noise_rec_vals.reshape(-1)
            injected_rec_vals = injected_rec_vals.reshape(-1)

        plt.figure(figsize=(8, 4))
        plt.plot(orig_vals, label="Original", c="black")
        plt.plot(real_rec_vals, label="RealLatent Recon", c="blue", alpha=0.5)
        plt.plot(noise_rec_vals, label="Inputnoise Recon", c="red", alpha=0.2)  # Shallow color
        plt.plot(injected_rec_vals, label="InjectedLatent Recon", c="green", alpha=0.2)
        plt.legend()
        plt.title(f"Sample {idx+1}_scale_{noise_scale}_inputnoise")
        recon_plot = os.path.join(save_dir, f"recon_{idx+1}_inputnoise_scale_{noise_scale}.png")
        plt.savefig(recon_plot)
        plt.close()
        print(f"Saved recon comparison {idx+1} to {recon_plot}")


import os
from PIL import Image
import glob

def create_gif_from_latent_exploration(image_dir, output_gif, duration=500):
    """
    Create a GIF from images under the latent_exploration directory.

    :param image_dir: Directory containing the latent exploration images.
    :param output_gif: Path to save the generated GIF.
    :param duration: Duration of each frame in the GIF (in milliseconds).
    """
    # Get all image files sorted by their scale index in the filename
    image_files = sorted(
        glob.glob(os.path.join(image_dir, "pca*.png")),
        key=lambda x: int(x.split("_scale_")[-1].split(".png")[0])
    )

    # Ensure there are images to process
    if not image_files:
        print("No images found in the specified directory.")
        return

    # Load images
    images = [Image.open(image) for image in image_files]

    # Create GIF
    images[0].save(
        output_gif,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0
    )

    print(f"GIF saved at {output_gif}")