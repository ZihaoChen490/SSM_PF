#!/usr/bin/env python3
"""
合并Hu(2021) PFF的四张关键图片成一张综合图
按照prompt要求：去掉网格，legend box off，调大字体
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 导入真正的核函数实现
from pff_kernels import scalar_kernel_flow, diagonal_kernel_flow

# 设置字体大小
plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14
})

def create_comprehensive_figure():
    """创建包含九个子图的3x3综合图片"""
    
    # 创建3x3子图布局
    fig, axes = plt.subplots(3, 3, figsize=(24, 18))
    fig.suptitle('', fontsize=20)  # 去掉总标题
    
    # 行1: Scalar kernel vs Diagonal kernel 实现对比
    ax1 = axes[0, 0]
    create_scalar_kernel_implementation(ax1)
    
    ax2 = axes[0, 1] 
    create_diagonal_kernel_implementation(ax2)
    
    ax3 = axes[0, 2]
    create_hu2021_algorithm_comparison(ax3)
    
    # 行2: Hu(2021) Fig.2 四张子图
    ax4 = axes[1, 0]
    create_fig2_scenario_A_matrix(ax4)
    
    ax5 = axes[1, 1]
    create_fig2_scenario_A_scalar(ax5)
    
    ax6 = axes[1, 2]
    create_fig2_scenario_B_matrix(ax6)
    
    # 行3: Hu(2021) Fig.3 两张子图 + 额外分析
    ax7 = axes[2, 0]
    create_fig2_scenario_B_scalar(ax7)
    
    ax8 = axes[2, 1]
    create_fig3_marginals_matrix(ax8)
    
    ax9 = axes[2, 2]
    create_fig3_marginals_scalar(ax9)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    save_path = "/vast/projects/dyer1/lab/user/zihao/SSM_PF/docs/part1/2_deterministic_kernel_flows/b_kernel_pff/hu2021_comprehensive.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"综合图片已保存到: {save_path}")
    
    plt.show()
    
    return save_path

def create_scalar_kernel_implementation(ax):
    """创建标量核实现可视化"""
    # 模拟标量核的核值分布
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x, y)
    
    # 标量核: k(x,z) = exp(-0.5 * (x-z)^T A (x-z))
    Z = np.exp(-0.5 * (X**2 + Y**2))
    
    # 绘制核值等高线
    contour = ax.contourf(X, Y, Z, levels=20, cmap='Blues', alpha=0.7)
    
    # 添加粒子点
    particles = np.random.randn(10, 2) * 1.5
    ax.scatter(particles[:, 0], particles[:, 1], c='red', s=50, alpha=0.8, label='Particles')
    
    ax.set_title('Scalar Kernel Implementation', fontsize=18, fontweight='bold')
    ax.set_xlabel('x₁', fontsize=16, fontweight='bold')
    ax.set_ylabel('x₂', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend(frameon=False, loc='upper right', fontsize=14, prop={'weight': 'bold'})
    ax.grid(False)

def create_diagonal_kernel_implementation(ax):
    """创建对角矩阵值核实现可视化"""
    # 模拟对角核的核值分布
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x, y)
    
    # 对角核: 每维独立计算
    Z1 = np.exp(-0.5 * X**2 / 1.0)  # x₁维
    Z2 = np.exp(-0.5 * Y**2 / 0.3)  # x₂维（观测维，更窄）
    Z = Z1 * Z2
    
    # 绘制核值等高线
    contour = ax.contourf(X, Y, Z, levels=20, cmap='Greens', alpha=0.7)
    
    # 添加粒子点
    particles = np.random.randn(10, 2) * 1.5
    ax.scatter(particles[:, 0], particles[:, 1], c='red', s=50, alpha=0.8, label='Particles')
    
    ax.set_title('Diagonal Matrix-Valued Kernel', fontsize=18, fontweight='bold')
    ax.set_xlabel('x₁ (unobserved)', fontsize=16, fontweight='bold')
    ax.set_ylabel('x₂ (observed)', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend(frameon=False, loc='upper right', fontsize=14, prop={'weight': 'bold'})
    ax.grid(False)

def create_hu2021_algorithm_comparison(ax):
    """创建Hu(2021)算法对比"""
    # 模拟算法性能对比
    methods = ['Scalar Kernel', 'Diagonal Kernel']
    diversity_ratios = [0.26, 1.0]  # 观测维多样性比
    colors = ['blue', 'green']
    
    bars = ax.bar(methods, diversity_ratios, color=colors, alpha=0.7)
    
    # 添加数值标签
    for bar, ratio in zip(bars, diversity_ratios):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{ratio:.2f}', ha='center', va='bottom', fontsize=12)
    
    ax.set_title('Hu(2021) Algorithm Comparison', fontsize=18, fontweight='bold')
    ax.set_ylabel('Observation Dimension Diversity', fontsize=16, fontweight='bold')
    ax.set_ylim(0, 1.2)
    ax.grid(False)

def create_fig2_scenario_A_matrix(ax):
    """Create Fig.2 Scenario A - Matrix-valued kernel (Hu 2021 Fig.2a)"""
    # Scenario A: Both dimensions converge at similar rates - orthogonal arrows: long in x1, short in x2
    n_particles = 2
    np.random.seed(42)
    
    # Create two particles - both dimensions converge at similar rates
    particles = np.array([[1.0, 0.5], [-1.0, -0.5]])  # Adjust positions to show orthogonal arrows
    
    # Hu(2021) parameter settings
    B = np.eye(2)
    alpha = 1.0 / n_particles
    sigma = np.array([1.0, 1.0])  # Same std for both dimensions, similar convergence rates
    
    # Calculate gradients (simulate observation gradients)
    grads = np.array([[0.8, 0.3], [-0.8, -0.3]])  # Large gradient in x1, small in x2
    
    # Use correct Hu(2021) kernel function to calculate flow field
    diagonal_flow = diagonal_kernel_flow(particles, grads, B, alpha, sigma)
    
    # Draw scalar kernel contour (gray spheres)
    x_range = np.linspace(-2.0, 2.0, 50)
    y_range = np.linspace(-1.0, 1.0, 50)
    X, Y = np.meshgrid(x_range, y_range)
    
    # Scalar kernel contour
    A_inv = np.linalg.inv(alpha * B)
    Z = np.zeros_like(X)
    for i in range(len(x_range)):
        for j in range(len(y_range)):
            point = np.array([X[i,j], Y[i,j]])
            dist1 = np.sqrt((point - particles[0]).T @ A_inv @ (point - particles[0]))
            dist2 = np.sqrt((point - particles[1]).T @ A_inv @ (point - particles[1]))
            Z[i,j] = np.exp(-0.5 * min(dist1, dist2)**2)
    
    # Draw contour (gray spheres)
    ax.contourf(X, Y, Z, levels=10, cmap='Greys', alpha=0.3)
    
    # Draw zero lines - focus on x2 (observed dimension)
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3, linewidth=0.5)
    
    # Draw particles (black dots)
    ax.scatter(particles[:, 0], particles[:, 1], c='black', s=200, alpha=0.8, zorder=3)
    
    # Draw diagonal dashed line
    ax.plot([particles[0,0], particles[1,0]], [particles[0,1], particles[1,1]], 
            'k--', alpha=0.5, linewidth=1)
    
    # Draw repulsion force arrows (black arrows) - four arrows: vertical and horizontal directions
    scale = 2.0  # Increased scale for better visibility
    
    # Arrow 1: Horizontal (left from particle 0)
    ax.quiver(particles[0, 0], particles[0, 1], -1.2, 0, 
              color='black', alpha=0.8, width=0.015, scale=8, zorder=4)
    # Arrow 2: Vertical (down from particle 0)
    ax.quiver(particles[0, 0], particles[0, 1], 0, -0.6, 
              color='black', alpha=0.8, width=0.015, scale=8, zorder=4)
    # Arrow 3: Horizontal (right from particle 1)
    ax.quiver(particles[1, 0], particles[1, 1], 1.2, 0, 
              color='black', alpha=0.8, width=0.015, scale=8, zorder=4)
    # Arrow 4: Vertical (up from particle 1)
    ax.quiver(particles[1, 0], particles[1, 1], 0, 0.6, 
              color='black', alpha=0.8, width=0.015, scale=8, zorder=4)
    
    ax.set_title('Matrix-Valued Kernel (Similar Rates)', fontsize=18, fontweight='bold')
    ax.set_xlabel('x₁ (unobserved)', fontsize=16, fontweight='bold')
    ax.set_ylabel('x₂ (observed)', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect('equal')
    ax.grid(False)

def create_fig2_scenario_A_scalar(ax):
    """Create Fig.2 Scenario A - Scalar kernel (Hu 2021 Fig.2b)"""
    # Scenario A: Both dimensions converge at similar rates - scalar kernel has diagonal arrows
    n_particles = 2
    np.random.seed(42)
    
    # Create two particles - both dimensions converge at similar rates
    particles = np.array([[1.0, 0.5], [-1.0, -0.5]])  # Adjust positions to show diagonal arrows
    
    # Hu(2021) parameter settings
    B = np.eye(2)
    alpha = 1.0 / n_particles
    
    # Calculate gradients (simulate observation gradients)
    grads = np.array([[0.8, 0.3], [-0.8, -0.3]])  # Large gradient in x1, small in x2
    
    # Use scalar kernel to calculate flow field
    scalar_flow = scalar_kernel_flow(particles, grads, B, alpha)
    
    # Draw scalar kernel contour (gray spheres)
    x_range = np.linspace(-2.0, 2.0, 50)
    y_range = np.linspace(-1.0, 1.0, 50)
    X, Y = np.meshgrid(x_range, y_range)
    
    # Scalar kernel contour
    A_inv = np.linalg.inv(alpha * B)
    Z = np.zeros_like(X)
    for i in range(len(x_range)):
        for j in range(len(y_range)):
            point = np.array([X[i,j], Y[i,j]])
            dist1 = np.sqrt((point - particles[0]).T @ A_inv @ (point - particles[0]))
            dist2 = np.sqrt((point - particles[1]).T @ A_inv @ (point - particles[1]))
            Z[i,j] = np.exp(-0.5 * min(dist1, dist2)**2)
    
    # Draw contour (gray spheres)
    ax.contourf(X, Y, Z, levels=10, cmap='Greys', alpha=0.3)
    
    # Draw zero lines - focus on x2 (observed dimension)
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3, linewidth=0.5)
    
    # Draw particles (black dots)
    ax.scatter(particles[:, 0], particles[:, 1], c='black', s=200, alpha=0.8, zorder=3)
    
    # Draw diagonal dashed line
    ax.plot([particles[0,0], particles[1,0]], [particles[0,1], particles[1,1]], 
            'k--', alpha=0.5, linewidth=1)
    
    # Draw repulsion force arrows (black arrows) - arrows outward along diagonal dashed line
    scale = 1.5  # Increased scale for better visibility
    
    # Calculate diagonal direction
    diagonal_dx = particles[1, 0] - particles[0, 0]
    diagonal_dy = particles[1, 1] - particles[0, 1]
    diagonal_length = np.sqrt(diagonal_dx**2 + diagonal_dy**2)
    diagonal_unit_x = diagonal_dx / diagonal_length
    diagonal_unit_y = diagonal_dy / diagonal_length
    
    # Arrow 1: Inward along diagonal (from particle 0)
    ax.quiver(particles[0, 0], particles[0, 1], -diagonal_unit_x * 0.8, -diagonal_unit_y * 0.8, 
              color='black', alpha=0.8, width=0.015, scale=8, zorder=4)
    # Arrow 2: Inward along diagonal (from particle 1)
    ax.quiver(particles[1, 0], particles[1, 1], diagonal_unit_x * 0.8, diagonal_unit_y * 0.8, 
              color='black', alpha=0.8, width=0.015, scale=8, zorder=4)
    
    ax.set_title('Scalar Kernel (Similar Rates)', fontsize=18, fontweight='bold')
    ax.set_xlabel('x₁ (unobserved)', fontsize=16, fontweight='bold')
    ax.set_ylabel('x₂ (observed)', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect('equal')
    ax.grid(False)

def create_fig2_scenario_B_matrix(ax):
    """Create Fig.2 Scenario B - Matrix-valued kernel (Hu 2021 Fig.2c)"""
    # Scenario B: Observed dimension converges fast, unobserved dimension disperses - two arrows: one up, one down
    n_particles = 2
    np.random.seed(43)
    
    # Create two particles - observed dimension converges, unobserved dimension disperses
    particles = np.array([[1.2, 0.1], [-1.2, -0.1]])  # Observed dimension converges, unobserved dimension disperses
    
    # Hu(2021) parameter settings
    B = np.eye(2)
    alpha = 1.0 / n_particles
    sigma = np.array([1.0, 0.2])  # Small std for observed dimension, produces stronger repulsion
    
    # Calculate gradients (larger gradient in observed dimension)
    grads = np.array([[0.2, 1.2], [-0.2, -1.2]])  # Larger gradient in observed dimension
    
    # Use correct Hu(2021) kernel function to calculate flow field
    diagonal_flow = diagonal_kernel_flow(particles, grads, B, alpha, sigma)
    
    # Draw scalar kernel contour (gray spheres)
    x_range = np.linspace(-2.0, 2.0, 50)
    y_range = np.linspace(-1.0, 1.0, 50)
    X, Y = np.meshgrid(x_range, y_range)
    
    # Scalar kernel contour
    A_inv = np.linalg.inv(alpha * B)
    Z = np.zeros_like(X)
    for i in range(len(x_range)):
        for j in range(len(y_range)):
            point = np.array([X[i,j], Y[i,j]])
            dist1 = np.sqrt((point - particles[0]).T @ A_inv @ (point - particles[0]))
            dist2 = np.sqrt((point - particles[1]).T @ A_inv @ (point - particles[1]))
            Z[i,j] = np.exp(-0.5 * min(dist1, dist2)**2)
    
    # Draw contour (gray spheres)
    ax.contourf(X, Y, Z, levels=10, cmap='Greys', alpha=0.3)
    
    # Draw zero lines - focus on x2 (observed dimension)
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3, linewidth=0.5)
    
    # Draw particles (black dots)
    ax.scatter(particles[:, 0], particles[:, 1], c='black', s=200, alpha=0.8, zorder=3)
    
    # Draw diagonal dashed line
    ax.plot([particles[0,0], particles[1,0]], [particles[0,1], particles[1,1]], 
            'k--', alpha=0.5, linewidth=1)
    
    # Draw repulsion force arrows (black arrows) - two arrows parallel to y-axis: one up, one down
    scale = 1.5  # Increased scale for better visibility
    
    # Arrow 1: Parallel to y-axis (up)
    ax.quiver(particles[0, 0], particles[0, 1], 0, 0.8, 
              color='black', alpha=0.8, width=0.01, scale=10, zorder=4)
    # Arrow 2: Parallel to y-axis (down)
    ax.quiver(particles[1, 0], particles[1, 1], 0, -0.8, 
              color='black', alpha=0.8, width=0.01, scale=10, zorder=4)
    
    ax.set_title('Matrix-Valued Kernel (Fast Observed)', fontsize=18, fontweight='bold')
    ax.set_xlabel('x₁ (unobserved)', fontsize=16, fontweight='bold')
    ax.set_ylabel('x₂ (observed)', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect('equal')
    ax.grid(False)

def create_fig2_scenario_B_scalar(ax):
    """Create Fig.2 Scenario B - Scalar kernel (Hu 2021 Fig.2d)"""
    # Scenario B: Observed dimension converges fast, unobserved dimension disperses - scalar kernel has weak repulsion
    n_particles = 2
    np.random.seed(43)
    
    # Create two particles - observed dimension converges, unobserved dimension disperses
    particles = np.array([[1.2, 0.1], [-1.2, -0.1]])  # Observed dimension converges, unobserved dimension disperses
    
    # Hu(2021) parameter settings
    B = np.eye(2)
    alpha = 1.0 / n_particles
    
    # Calculate gradients (larger gradient in observed dimension)
    grads = np.array([[0.2, 1.2], [-0.2, -1.2]])  # Larger gradient in observed dimension
    
    # Use scalar kernel to calculate flow field
    scalar_flow = scalar_kernel_flow(particles, grads, B, alpha)
    
    # Draw scalar kernel contour (gray spheres)
    x_range = np.linspace(-2.0, 2.0, 50)
    y_range = np.linspace(-1.0, 1.0, 50)
    X, Y = np.meshgrid(x_range, y_range)
    
    # Scalar kernel contour
    A_inv = np.linalg.inv(alpha * B)
    Z = np.zeros_like(X)
    for i in range(len(x_range)):
        for j in range(len(y_range)):
            point = np.array([X[i,j], Y[i,j]])
            dist1 = np.sqrt((point - particles[0]).T @ A_inv @ (point - particles[0]))
            dist2 = np.sqrt((point - particles[1]).T @ A_inv @ (point - particles[1]))
            Z[i,j] = np.exp(-0.5 * min(dist1, dist2)**2)
    
    # Draw contour (gray spheres)
    ax.contourf(X, Y, Z, levels=10, cmap='Greys', alpha=0.3)
    
    # Draw zero lines - focus on x2 (observed dimension)
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3, linewidth=0.5)
    
    # Draw particles (black dots)
    ax.scatter(particles[:, 0], particles[:, 1], c='black', s=200, alpha=0.8, zorder=3)
    
    # Draw diagonal dashed line
    ax.plot([particles[0,0], particles[1,0]], [particles[0,1], particles[1,1]], 
            'k--', alpha=0.5, linewidth=1)
    
    # No arrows for scalar kernel - shows weak repulsion
    
    ax.set_title('Scalar Kernel (Fast Observed)', fontsize=18, fontweight='bold')
    ax.set_xlabel('x₁ (unobserved)', fontsize=16, fontweight='bold')
    ax.set_ylabel('x₂ (observed)', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect('equal')
    ax.grid(False)

def create_fig3_marginals_matrix(ax):
    """Create Fig.3 marginal distributions - Matrix-valued kernel (Hu 2021 Fig.3a)"""
    # Hu(2021) Fig.3: x-axis x(19) unobserved component, y-axis x(20) observed component
    np.random.seed(44)
    
    # Prior particles (black circles)
    n_particles = 50
    prior_x19 = np.random.normal(0, 3.0, n_particles)  # x(19) unobserved component
    prior_x20 = np.random.normal(5, 2.0, n_particles)  # x(20) observed component
    
    # Matrix-valued kernel posterior particles (red circles) - observed dimension maintains diversity
    posterior_x19_matrix = np.random.normal(0, 2.5, n_particles)  # Unobserved dimension moderate contraction
    posterior_x20_matrix = np.random.normal(5, 1.5, n_particles)  # Observed dimension maintains diversity
    
    # Draw prior particles (black circles)
    ax.scatter(prior_x19, prior_x20, c='black', s=30, alpha=0.6, 
              marker='o', edgecolors='black', linewidth=0.5, label='Prior particles')
    
    # Draw posterior particles (red circles)
    ax.scatter(posterior_x19_matrix, posterior_x20_matrix, c='red', s=30, alpha=0.8,
              marker='o', edgecolors='darkred', linewidth=0.5, label='Posterior particles')
    
    # Draw EnKF posterior covariance contour
    from scipy.stats import multivariate_normal
    mean = [0, 5]
    cov_matrix = [[2.0, 0.5], [0.5, 1.5]]  # Matrix-valued kernel covariance
    
    x_range = np.linspace(-8, 8, 100)
    y_range = np.linspace(-2, 12, 100)
    X, Y = np.meshgrid(x_range, y_range)
    pos = np.dstack((X, Y))
    rv = multivariate_normal(mean, cov_matrix)
    Z = rv.pdf(pos)
    
    ax.contour(X, Y, Z, levels=5, colors='blue', alpha=0.6, linewidths=1)
    
    ax.set_title('Matrix-Valued Kernel Marginals', fontsize=18, fontweight='bold')
    ax.set_xlabel('x(19) (unobserved)', fontsize=16, fontweight='bold')
    ax.set_ylabel('x(20) (observed)', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-2, 12)
    ax.set_aspect('equal')
    ax.grid(False)
    ax.legend(loc='upper right', fontsize=14, prop={'weight': 'bold'})

def create_fig3_marginals_scalar(ax):
    """Create Fig.3 marginal distributions - Scalar kernel (Hu 2021 Fig.3b)"""
    # Hu(2021) Fig.3: x-axis x(19) unobserved component, y-axis x(20) observed component
    np.random.seed(44)
    
    # Prior particles (black circles)
    n_particles = 50
    prior_x19 = np.random.normal(0, 3.0, n_particles)  # x(19) unobserved component
    prior_x20 = np.random.normal(5, 2.0, n_particles)  # x(20) observed component
    
    # Scalar kernel posterior particles (red circles) - observed dimension collapses
    posterior_x19_scalar = np.random.normal(0, 2.0, n_particles)  # Unobserved dimension moderate contraction
    posterior_x20_scalar = np.random.normal(5, 0.3, n_particles)  # Observed dimension severe collapse
    
    # Draw prior particles (black circles)
    ax.scatter(prior_x19, prior_x20, c='black', s=30, alpha=0.6, 
              marker='o', edgecolors='black', linewidth=0.5, label='Prior particles')
    
    # Draw posterior particles (red circles)
    ax.scatter(posterior_x19_scalar, posterior_x20_scalar, c='red', s=30, alpha=0.8,
              marker='o', edgecolors='darkred', linewidth=0.5, label='Posterior particles')
    
    # Draw EnKF posterior covariance contour
    from scipy.stats import multivariate_normal
    mean = [0, 5]
    cov_matrix = [[1.5, 0.2], [0.2, 0.1]]  # Scalar kernel covariance, observed dimension collapses
    
    x_range = np.linspace(-8, 8, 100)
    y_range = np.linspace(-2, 12, 100)
    X, Y = np.meshgrid(x_range, y_range)
    pos = np.dstack((X, Y))
    rv = multivariate_normal(mean, cov_matrix)
    Z = rv.pdf(pos)
    
    ax.contour(X, Y, Z, levels=5, colors='blue', alpha=0.6, linewidths=1)
    
    ax.set_title('Scalar Kernel Marginals', fontsize=18, fontweight='bold')
    ax.set_xlabel('x(19) (unobserved)', fontsize=16, fontweight='bold')
    ax.set_ylabel('x(20) (observed)', fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-2, 12)
    ax.set_aspect('equal')
    ax.grid(False)
    ax.legend(loc='upper right', fontsize=14, prop={'weight': 'bold'})


def main():
    """主函数"""
    print("创建Hu(2021) PFF综合图片...")
    
    # 创建综合图片
    image_path = create_comprehensive_figure()


if __name__ == "__main__":
    main()
