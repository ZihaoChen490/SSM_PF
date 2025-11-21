"""
PFF kernel implementations: scalar kernel vs diagonal matrix-valued kernel.
Based on Hu(2021) Algorithm 1 and equations (4)-(7), (16)-(23).
"""

import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt


def scalar_kernel_flow(particles: np.ndarray, grads: np.ndarray, 
                      B: np.ndarray, alpha: float, A_inv: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Scalar kernel particle flow (traditional approach).
    
    Based on traditional SVGD formulation:
    
    Particle flow:
    f_s(x) = B * (1/N_p) * Σ_{j=1}^{N_p} [k(x, x_j^{(s)}) * ∇_{x_j} log p(x_j^{(s)}|y) + ∇_{x_j} k(x, x_j^{(s)})]
    
    Scalar kernel:
    k(x, x') = exp(-(1/2) * (x - x')^T A^{-1} (x - x'))
    
    where A = α * B (kernel covariance matrix)
    
    Args:
        particles: (N, d) particle states x_i^{(s)}
        grads: (N, d) gradients ∇_{x_i} log p(x_i|y) 
        B: (d, d) prior covariance matrix (used as preconditioner)
        alpha: kernel width parameter
        A_inv: (d, d) inverse of A = (α * B)^{-1}, computed if None
        
    Returns:
        flow: (N, d) particle flow vectors f_s(x_i)
    """
    N, d = particles.shape
    
    if A_inv is None:
        A_inv = np.linalg.inv(alpha * B)
    
    x = particles
    # Pairwise differences: Δ_{ij} = x_i - x_j
    Δ = x[:, None, :] - x[None, :, :]  # (N, N, d)
    
    # Scalar kernel: k_{ij} = exp(-(1/2) * Δ_{ij}^T A^{-1} Δ_{ij})
    quad = np.einsum('...i,ij,...j->...', Δ, A_inv, Δ)  # (N, N)
    k = np.exp(-0.5 * quad)
    
    # Attraction term: Σ_j k_{ij} * ∇_{x_j} log p(x_j|y)
    attract = k @ grads  # (N, d)
    
    # Repulsion term: ∇_{x_j} k(x_i, x_j) = -A^{-1} Δ_{ij} * k_{ij}
    repulse = -np.einsum('ij,ijc->ic', k, (Δ @ A_inv.T))  # (N, d)
    
    # Total flow: f_s(x_i) = B * (1/N_p) * Σ_j [attract + repulse]
    flow = (B @ (attract + repulse).T / N).T  # (N, d)
    
    return flow


def diagonal_kernel_flow(particles: np.ndarray, grads: np.ndarray,
                        B: np.ndarray, alpha: float, sigma: np.ndarray) -> np.ndarray:
    """
    Diagonal matrix-valued kernel particle flow (Hu 2021 approach).
    
    Based on Hu(2021) equations:
    
    Eq.(6) - Particle flow:
    f_s(x) = B * (1/N_p) * Σ_{j=1}^{N_p} [K(x, x_j^{(s)}) * ∇_{x_j} log p(x_j^{(s)}|y) + ∇_{x_j} · K(x, x_j^{(s)})]
    
    Eq.(21) - Diagonal kernel components:
    κ^{(a)}(x^{(a)}, x'^{(a)}) = exp(-(1/2) * α * ((x^{(a)} - x'^{(a)})/σ^{(a)})^2)
    
    Eq.(23) - Kernel divergence:
    ∇_{x'} · K(x,x') = (∂/∂x'^{(1)} κ^{(1)}(x^{(1)}, x'^{(1)}), ..., ∂/∂x'^{(n_x)} κ^{(n_x)}(x^{(n_x)}, x'^{(n_x)}))^T
    
    where: ∂/∂x'^{(a)} κ^{(a)}(x^{(a)}, x'^{(a)}) = (α/(σ^{(a)})^2) * (x^{(a)} - x'^{(a)}) * κ^{(a)}(x^{(a)}, x'^{(a)})
    
    Args:
        particles: (N, d) particle states x_i^{(s)}
        grads: (N, d) gradients ∇_{x_i} log p(x_i|y)
        B: (d, d) prior covariance matrix (preconditioner)
        alpha: kernel width parameter α ≈ 1/N_p
        sigma: (d,) prior standard deviations σ^{(a)} for each dimension
        
    Returns:
        flow: (N, d) particle flow vectors f_s(x_i)
    """
    N, d = particles.shape
    x = particles
    
    # Pairwise differences: Δ_{ij}^{(a)} = x_i^{(a)} - x_j^{(a)}
    Δ = x[:, None, :] - x[None, :, :]  # (N, N, d)
    
    # Diagonal kernel Eq.(21): κ^{(a)}(x^{(a)}, x'^{(a)}) = exp(-(1/2) * α * ((x^{(a)} - x'^{(a)})/σ^{(a)})^2)
    kernel_values = np.exp(-0.5 * alpha * (Δ / sigma[None, None, :])**2)  # (N, N, d)
    
    # Attraction term: Σ_j K(x_i, x_j) * ∇_{x_j} log p(x_j|y)
    attract = np.einsum('ijc,jc->ic', kernel_values, grads)  # (N, d)
    
    # Repulsion term Eq.(23): ∇_{x_j} · K(x_i, x_j)
    # ∂/∂x_j^{(a)} κ^{(a)}(x_i^{(a)}, x_j^{(a)}) = (α/(σ^{(a)})^2) * (x_i^{(a)} - x_j^{(a)}) * κ^{(a)}(x_i^{(a)}, x_j^{(a)})
    repulse_coeff = alpha / (sigma**2)  # (d,)
    repulse = np.einsum('ijc,c,ijc->ic', Δ, repulse_coeff, kernel_values)  # (N, d)
    
    # Total flow Eq.(6): f_s(x_i) = B * (1/N_p) * Σ_j [attract + repulse]
    flow = (B @ (attract + repulse).T / N).T  # (N, d)
    
    return flow


def compute_flow_strength(flow: np.ndarray) -> float:
    """Compute L2 norm of flow strength for adaptive step size"""
    return np.sqrt(np.mean(np.sum(flow**2, axis=1)))


def adaptive_step_size(flow_strength: float, prev_strength: float, 
                      step_size: float, min_step: float = 1e-6, 
                      max_step: float = 1.0, growth_factor: float = 1.4) -> float:
    """
    Adaptive step size based on flow strength evolution.
    Based on Hu(2021) recommendations.
    """
    if prev_strength is None:
        return step_size
    
    # If flow strength is decreasing, increase step size
    if flow_strength < prev_strength:
        new_step = min(step_size * growth_factor, max_step)
    else:
        new_step = max(step_size / growth_factor, min_step)
    
    return new_step


def pff_step(particles: np.ndarray, grads: np.ndarray, B: np.ndarray,
             alpha: float, kernel_type: str = "diagonal", 
             sigma: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """
    Single PFF step with adaptive step size.
    
    Args:
        particles: (N, d) particle states
        grads: (N, d) gradients
        B: (d, d) prior covariance
        alpha: kernel width
        kernel_type: "scalar" or "diagonal"
        sigma: (d,) prior std devs for diagonal kernel
        
    Returns:
        flow: (N, d) flow vectors
        flow_strength: scalar flow strength
    """
    if kernel_type == "scalar":
        flow = scalar_kernel_flow(particles, grads, B, alpha)
    elif kernel_type == "diagonal":
        if sigma is None:
            sigma = np.sqrt(np.diag(B))
        flow = diagonal_kernel_flow(particles, grads, B, alpha, sigma)
    else:
        raise ValueError(f"Unknown kernel type: {kernel_type}")
    
    flow_strength = compute_flow_strength(flow)
    return flow, flow_strength


def visualize_kernel_comparison_2d():
    """
    Create 2D visualization comparing scalar vs diagonal kernels.
    This reproduces the key insight from Fig.2 of Hu(2021).
    """
    # Create a simple 2D scenario
    np.random.seed(42)
    N, d = 20, 2
    
    # Two particles: one in observed dim (y), one in unobserved dim (x)
    particles = np.array([[0.0, 0.0], [2.0, 0.0]])  # (2, 2)
    
    # Gradients: strong in y-dimension (observed), weak in x-dimension (unobserved)
    grads = np.array([[0.0, 5.0], [0.0, 5.0]])  # (2, 2)
    
    # Prior covariance (isotropic)
    B = np.eye(2)
    alpha = 0.1
    sigma = np.sqrt(np.diag(B))
    
    # Create grid for visualization
    x_grid = np.linspace(-3, 3, 20)
    y_grid = np.linspace(-3, 3, 20)
    X, Y = np.meshgrid(x_grid, y_grid)
    grid_points = np.stack([X.ravel(), Y.ravel()], axis=1)  # (400, 2)
    
    # Compute flows on grid
    scalar_flows = []
    diagonal_flows = []
    
    for point in grid_points:
        # Add point to particle set temporarily
        temp_particles = np.vstack([particles, point.reshape(1, -1)])
        temp_grads = np.vstack([grads, np.array([0.0, 5.0])])
        
        # Scalar kernel flow
        s_flow, _ = pff_step(temp_particles, temp_grads, B, alpha, "scalar")
        scalar_flows.append(s_flow[-1])  # Flow for the grid point
        
        # Diagonal kernel flow  
        d_flow, _ = pff_step(temp_particles, temp_grads, B, alpha, "diagonal", sigma)
        diagonal_flows.append(d_flow[-1])  # Flow for the grid point
    
    scalar_flows = np.array(scalar_flows)
    diagonal_flows = np.array(diagonal_flows)
    
    # Plot comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Scalar kernel
    ax1.quiver(X, Y, scalar_flows[:, 0].reshape(20, 20), 
               scalar_flows[:, 1].reshape(20, 20), alpha=0.7)
    ax1.scatter(particles[:, 0], particles[:, 1], c='red', s=100, marker='o')
    ax1.set_title('Scalar Kernel Flow Field')
    ax1.set_xlabel('Unobserved dimension (x)')
    ax1.set_ylabel('Observed dimension (y)')
    ax1.grid(True, alpha=0.3)
    
    # Diagonal kernel
    ax2.quiver(X, Y, diagonal_flows[:, 0].reshape(20, 20),
               diagonal_flows[:, 1].reshape(20, 20), alpha=0.7)
    ax2.scatter(particles[:, 0], particles[:, 1], c='red', s=100, marker='o')
    ax2.set_title('Diagonal Matrix-Valued Kernel Flow Field')
    ax2.set_xlabel('Unobserved dimension (x)')
    ax2.set_ylabel('Observed dimension (y)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/vast/projects/dyer1/lab/user/zihao/SSM_PF/experiments/kernel_comparison_2d.png', dpi=150)
    plt.show()
    
    print("2D kernel comparison visualization completed!")


def main():
    """Main function for PFF kernel testing."""
    # Test kernel implementations
    print("Testing PFF kernel implementations...")
    
    # Simple test case
    N, d = 10, 3
    particles = np.random.randn(N, d)
    grads = np.random.randn(N, d)
    B = np.eye(d)
    alpha = 0.1
    sigma = np.ones(d)
    
    # Test scalar kernel
    s_flow, s_strength = pff_step(particles, grads, B, alpha, "scalar")
    print(f"Scalar kernel flow strength: {s_strength:.4f}")
    
    # Test diagonal kernel
    d_flow, d_strength = pff_step(particles, grads, B, alpha, "diagonal", sigma)
    print(f"Diagonal kernel flow strength: {d_strength:.4f}")
    
    # Create 2D visualization
    visualize_kernel_comparison_2d()
    
    print("PFF kernel tests completed!")

if __name__ == "__main__":
    main()
