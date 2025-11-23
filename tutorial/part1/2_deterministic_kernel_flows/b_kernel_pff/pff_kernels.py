"""
PFF kernel implementations: scalar kernel vs diagonal matrix-valued kernel.
Based on Hu(2021) Algorithm 1 and equations (4)-(7), (16)-(23).
"""

import numpy as np
from typing import Optional


def scalar_kernel_flow(
    particles: np.ndarray,
    grads: np.ndarray,
    B: np.ndarray,
    bandwidth: Optional[float] = None,
) -> np.ndarray:
    """
    Scalar RBF kernel for SVGD / PFF flow:
        k(x, z) = exp(-||x - z||^2 / h^2)
    
    flow(x_i) = B * (1/N) * Σ_j [ k_ij * ∇_xj log p(x_j) + ∇_xj k(x_i, x_j) ]
    """
    N, d = particles.shape
    x = particles
    
    # Pairwise differences Δ_ij = x_i - x_j, shape (N, N, d)
    Δ = x[:, None, :] - x[None, :, :]
    
    # Pairwise squared distances ||x_i - x_j||^2, shape (N, N)
    sq_dist = np.sum(Δ ** 2, axis=-1)
    
    # Adaptive bandwidth (median trick)
    if bandwidth is None:
        med_sq = np.median(sq_dist)
        if med_sq <= 0:
            h2 = 1.0
        else:
            h2 = med_sq / np.log(N + 1.0)
    else:
        h2 = float(bandwidth) ** 2
    
    if h2 <= 1e-12:
        h2 = 1.0
    
    # RBF kernel matrix k_ij
    k = np.exp(-sq_dist / h2)  # (N, N)
    
    # Attraction: Σ_j k_ij * grad_j
    attract = k @ grads  # (N, d)
    
    # Repulsion: ∇_{x_j} k(x_i, x_j) = 2/h^2 * k_ij * (x_i - x_j)
    repulse = (2.0 / h2) * np.einsum("ij,ijc->ic", k, Δ)  # (N, d)
    
    # Precondition by B
    flow = (B @ (attract + repulse).T / N).T  # (N, d)
    
    return flow


def diagonal_kernel_flow(
    particles: np.ndarray,
    grads: np.ndarray,
    B: np.ndarray,
    bandwidths: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Diagonal matrix-valued kernel:
        Kernel for dimension a: k_a(x_a, z_a) = exp(-(x_a - z_a)^2 / h_a^2)
    
    Each dimension has an independent kernel, forming a diag(k_1, ..., k_d) overall kernel.
    """
    N, d = particles.shape
    x = particles
    
    # Δ_ij^a = x_i^a - x_j^a
    Δ = x[:, None, :] - x[None, :, :]  # (N, N, d)
    
    if bandwidths is None:
        # Use median trick to estimate h_a^2 for each dimension
        sq = Δ ** 2  # (N, N, d)
        flat = sq.reshape(-1, d)  # (N*N, d)
        med_sq = np.median(flat, axis=0)  # (d,)
        h2 = med_sq / np.log(N + 1.0)
        h2[h2 <= 0] = 1.0
    else:
        h2 = np.asarray(bandwidths, dtype=float) ** 2  # (d,)
    
    # Per-dim kernels: k_a, shape (N, N, d)
    k_a = np.exp(-Δ ** 2 / h2[None, None, :])
    
    # Attraction: Σ_j k_a(x_i, x_j) * grad_j (per-dimension weighted)
    attract = np.einsum("ijc,jc->ic", k_a, grads)  # (N, d)
    
    # Repulsion per dimension:
    # ∇_{x_j^a} k_a = 2/h_a^2 * k_a * (x_i^a - x_j^a)
    coeff = 2.0 / h2  # (d,)
    repulse = np.einsum("ijc,c,ijc->ic", Δ, coeff, k_a)  # (N, d)
    
    flow = (B @ (attract + repulse).T / N).T  # (N, d)
    
    return flow
