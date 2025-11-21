"""
Hu(2021) Algorithm 1 准确实现
严格按照论文中的Algorithm 1实现核嵌入粒子流滤波器
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class Hu2021Algorithm1:
    """
    Hu(2021) Algorithm 1 的准确实现
    
    严格按照论文Algorithm 1的步骤实现核嵌入粒子流滤波器
    """
    
    def __init__(self, n_particles: int, n_x: int, alpha: float = 0.05, 
                 r_in: float = 4.0, max_steps: int = 100):
        """
        初始化Hu(2021) Algorithm 1
        
        Args:
            n_particles: 粒子数 N_p
            n_x: 状态维数 N_x  
            alpha: 核宽度参数
            r_in: 局地化半径
            max_steps: 最大伪时间步数
        """
        self.n_particles = n_particles
        self.n_x = n_x
        self.alpha = alpha
        self.r_in = r_in
        self.max_steps = max_steps
        
        # 初始化变量
        self.x_0 = None  # 集合均值
        self.X = None    # 集合扰动矩阵
        self.B = None    # 先验协方差
        self.s = 0      # 伪时间
        
    def initialize_ensemble(self, x_ensemble: np.ndarray):
        """
        初始化集合 (Algorithm 1 初始化步骤)
        
        Args:
            x_ensemble: 先验集合 (N_x × N_p)
        """
        # 集合均值
        self.x_0 = np.mean(x_ensemble, axis=1)  # (N_x,)
        
        # 集合扰动矩阵
        self.X = x_ensemble - self.x_0[:, None]  # (N_x, N_p)
        
        # 先验协方差矩阵
        self.B = (1 / (self.n_particles - 1)) * self.X @ self.X.T  # (N_x, N_x)
        
        # 局地化 (方程28-29)
        self.B = self._localize_covariance(self.B)
        
        # 初始化伪时间
        self.s = 0
        
    def _localize_covariance(self, B: np.ndarray) -> np.ndarray:
        """
        局地化协方差矩阵 (方程28-29)
        """
        B_localized = B.copy()
        n_x = B.shape[0]
        
        for i in range(n_x):
            for j in range(n_x):
                # 周期距离
                d = min(abs(i - j), n_x - abs(i - j))
                # 局地化函数
                B_localized[i, j] *= np.exp(-d**2 / self.r_in**2)
        
        return B_localized
    
    def _compute_gradients(self, particles: np.ndarray, observation: np.ndarray, 
                         obs_indices: np.ndarray, obs_noise_cov: np.ndarray,
                         obs_operator: str = "linear") -> np.ndarray:
        """
        计算梯度 (Algorithm 1 步骤1)
        
        Args:
            particles: 当前粒子 (N_x × N_p)
            observation: 观测值 (N_y,)
            obs_indices: 观测索引 (N_y,)
            obs_noise_cov: 观测噪声协方差 (N_y × N_y)
            obs_operator: 观测算子类型
            
        Returns:
            grads: 梯度 (N_x × N_p)
        """
        n_y = len(obs_indices)
        grads = np.zeros((self.n_x, self.n_particles))
        
        for i in range(self.n_particles):
            # 模拟观测
            if obs_operator == "linear":
                y_i = particles[obs_indices, i]
                H_i = np.zeros((n_y, self.n_x))
                H_i[np.arange(n_y), obs_indices] = 1.0
            elif obs_operator == "abs":
                y_i = np.abs(particles[obs_indices, i])
                H_i = np.zeros((n_y, self.n_x))
                H_i[np.arange(n_y), obs_indices] = np.sign(particles[obs_indices, i])
            elif obs_operator == "exp":
                y_i = np.exp(particles[obs_indices, i])
                H_i = np.zeros((n_y, self.n_x))
                H_i[np.arange(n_y), obs_indices] = np.exp(particles[obs_indices, i])
            elif obs_operator == "square":
                y_i = particles[obs_indices, i]**2
                H_i = np.zeros((n_y, self.n_x))
                H_i[np.arange(n_y), obs_indices] = 2.0 * particles[obs_indices, i]
            
            # 后验对数梯度 (Algorithm 1 方程)
            innovation = observation - y_i
            likelihood_grad = H_i.T @ np.linalg.solve(obs_noise_cov, innovation)
            prior_grad = -np.linalg.solve(self.B, particles[:, i] - self.x_0)
            
            grads[:, i] = likelihood_grad + prior_grad
        
        return grads
    
    def _compute_particle_flow(self, particles: np.ndarray, grads: np.ndarray) -> np.ndarray:
        """
        计算粒子流 (Algorithm 1 步骤2 - 核心创新)
        
        Args:
            particles: 当前粒子 (N_x × N_p)
            grads: 梯度 (N_x × N_p)
            
        Returns:
            flows: 粒子流 (N_x × N_p)
        """
        flows = np.zeros((self.n_x, self.n_particles))
        
        # 对每个维度d (Algorithm 1 核心循环)
        for d in range(self.n_x):
            for i in range(self.n_particles):
                f_s_i_d = 0.0  # 第i个粒子第d维的粒子流
                
                # 第d维分量
                x_i_d = particles[d, i]
                grad_i_d = grads[d, i]
                
                # 对所有其他粒子j
                for j in range(self.n_particles):
                    x_j_d = particles[d, j]
                    
                    # 对角矩阵值核 (方程21)
                    K_i_j_d = np.exp(-0.5 * (x_i_d - x_j_d)**2 / (self.alpha * self.B[d, d]))
                    
                    # 核的梯度 (方程23)
                    dK_dx_i_j_d = -(x_i_d - x_j_d) / (self.alpha * self.B[d, d]) * K_i_j_d
                    
                    # 积分部分 (方程6)
                    f_s_i_d += (1 / self.n_particles) * (K_i_j_d * grad_i_d + dK_dx_i_j_d)
                
                flows[d, i] = f_s_i_d
        
        # 乘以B得到粒子流 (方程6)
        flows = self.B @ flows  # (N_x × N_p)
        
        return flows
    
    def _adaptive_step_size(self, flow_magnitude: float, prev_magnitude: float, 
                           step_size: float, obs_operator: str) -> float:
        """
        自适应步长 (Algorithm 1 自适应策略)
        """
        if prev_magnitude is None:
            # 初始步长选择
            if obs_operator in ["linear", "abs"]:
                return 0.05
            elif obs_operator in ["square", "exp"]:
                return 0.001
            else:
                return 0.05
        
        # 自适应调整
        if flow_magnitude < prev_magnitude:
            return min(step_size * 1.4, 1.0)  # 增大步长
        else:
            return max(step_size / 1.4, 1e-6)  # 减小步长
    
    def assimilate_observation(self, particles: np.ndarray, observation: np.ndarray,
                             obs_indices: np.ndarray, obs_noise_cov: np.ndarray,
                             obs_operator: str = "linear") -> Dict[str, Any]:
        """
        同化观测 (Algorithm 1 主循环)
        
        Args:
            particles: 粒子 (N_x × N_p)
            observation: 观测值 (N_y,)
            obs_indices: 观测索引 (N_y,)
            obs_noise_cov: 观测噪声协方差 (N_y × N_y)
            obs_operator: 观测算子类型
            
        Returns:
            results: 同化结果
        """
        # 初始化
        current_particles = particles.copy()
        step_size = self._adaptive_step_size(None, None, 0.0, obs_operator)
        prev_flow_magnitude = None
        
        flow_magnitudes = []
        step_sizes = []
        
        # 主循环 (Algorithm 1 repeat until stopping criterion)
        for step in range(self.max_steps):
            # 步骤1: 计算梯度
            grads = self._compute_gradients(current_particles, observation, 
                                          obs_indices, obs_noise_cov, obs_operator)
            
            # 步骤2: 计算粒子流
            flows = self._compute_particle_flow(current_particles, grads)
            
            # 步骤3: 更新粒子
            current_particles += step_size * flows
            
            # 自适应步长
            flow_magnitude = np.sqrt(np.mean(np.sum(flows**2, axis=0)))
            step_size = self._adaptive_step_size(flow_magnitude, prev_flow_magnitude, 
                                               step_size, obs_operator)
            
            # 存储诊断信息
            flow_magnitudes.append(flow_magnitude)
            step_sizes.append(step_size)
            prev_flow_magnitude = flow_magnitude
            
            # 检查收敛
            if flow_magnitude < 1e-6:
                break
        
        # 更新伪时间
        self.s += 1
        
        return {
            'particles': current_particles,
            'flow_magnitudes': flow_magnitudes,
            'step_sizes': step_sizes,
            'n_steps': len(flow_magnitudes),
            'final_flow_magnitude': flow_magnitudes[-1] if flow_magnitudes else 0.0
        }


def run_hu2021_algorithm1_experiment():
    """
    运行Hu(2021) Algorithm 1实验
    """
    print("Running Hu(2021) Algorithm 1 Experiment")
    print("="*50)
    
    # 参数设置
    n_x = 1000
    n_particles = 20
    alpha = 0.05
    r_in = 4.0
    
    # 生成先验集合
    np.random.seed(42)
    x_ensemble = np.random.randn(n_x, n_particles)  # (N_x × N_p)
    
    # 生成观测
    obs_indices = np.arange(0, n_x, 4)  # 25%观测
    n_y = len(obs_indices)
    obs_noise_cov = 0.5 * np.eye(n_y)
    
    # 真实状态
    truth = np.random.randn(n_x)
    observation = truth[obs_indices] + np.random.multivariate_normal(np.zeros(n_y), obs_noise_cov)
    
    # 初始化算法
    pff = Hu2021Algorithm1(n_particles=n_particles, n_x=n_x, alpha=alpha, r_in=r_in)
    pff.initialize_ensemble(x_ensemble)
    
    # 同化观测
    results = pff.assimilate_observation(
        particles=x_ensemble,
        observation=observation,
        obs_indices=obs_indices,
        obs_noise_cov=obs_noise_cov,
        obs_operator="linear"
    )
    
    # 输出结果
    print(f"Algorithm 1 completed in {results['n_steps']} steps")
    print(f"Final flow magnitude: {results['final_flow_magnitude']:.6f}")
    print(f"Particle shape: {results['particles'].shape}")
    
    # 计算RMSE
    posterior_mean = np.mean(results['particles'], axis=1)
    rmse = np.sqrt(np.mean((posterior_mean - truth)**2))
    print(f"RMSE: {rmse:.4f}")
    
    return results


if __name__ == "__main__":
    results = run_hu2021_algorithm1_experiment()
    print("Hu(2021) Algorithm 1 implementation completed!")
