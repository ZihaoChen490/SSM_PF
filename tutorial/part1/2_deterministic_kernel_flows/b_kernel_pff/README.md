# Hu(2021) PFF Implementation - 核嵌入粒子流滤波器

本目录包含Hu(2021)粒子流滤波器(PFF)的完整实现，包括标量核和对角矩阵值核的对比，以及复现论文关键图表的实验。

## 📚 参考文献

**Hu, C.-C., & van Leeuwen, P.J. (2021). A particle flow filter for high-dimensional system applications.** *Quarterly Journal of the Royal Meteorological Society*, 147(738), 2774-2796.

## 🎯 核心贡献

本实现复现了Hu(2021)的关键发现：

1. **观测维塌缩现象**：展示标量核在高维稀疏观测场景下如何导致观测维粒子塌缩
2. **对角矩阵值核**：展示提出的对角核如何通过维持每维独立的排斥力来防止塌缩
3. **高维性能**：在1000维L96系统上验证稀疏观测场景下的性能

## 📁 文件结构

```
b_kernel_pff/
├── hu2021_pff_core.py           # Hu(2021) PFF核心实现
├── l96.py                       # L96模型实现
├── pff_kernels.py               # PFF核函数实现
├── pff_filter.py                # PFF滤波器实现
├── fig2_flow_fields.py          # Fig.2复现：2D流场对比
├── fig2_demo.py                 # Fig.2演示脚本
├── fig3_marginals.py            # Fig.3复现：边缘分布分析
├── sweep_alpha.py               # Alpha参数敏感性分析
├── run_hu2021_experiments.py    # Hu(2021)主实验脚本
├── run_all_experiments.py       # 完整实验套件
├── experiment_report.txt        # 实验报告
├── experiments_README.md        # 原始实验说明
└── README.md                    # 本文件
```

### 图片文件位置
```
docs/part1/2_deterministic_kernel_flows/b_kernel_pff/
├── fig2_scenario_A.png          # 场景A流场图
├── fig2_scenario_B.png          # 场景B流场图
├── fig3_marginals.png           # 边缘分布对比
├── fig3_convergence.png         # 收敛分析
├── kernel_comparison_2d.png     # 2D核对比
├── l96_test.png                 # L96测试图
└── README.md                    # 结果总结
```

## 🚀 快速开始

### 运行所有实验
```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF/tutorial/part1/2_deterministic_kernel_flows/b_kernel_pff
python run_hu2021_experiments.py
```

### 运行单个实验
```bash
# 复现Fig.2 (2D流场)
python fig2_flow_fields.py

# 复现Fig.3 (边缘分布)
python fig3_marginals.py
```

## 🔬 实验详情

### 1. 核心算法 (`hu2021_pff_core.py`)
- **Hu(2021) PFF类**：完整的粒子流滤波器实现
- **标量核流**：传统方法，使用单一核函数
- **对角矩阵值核流**：Hu(2021)创新，每维独立核函数
- **自适应步长**：基于流强度的自适应步长控制
- **局地化**：高斯局地化协方差矩阵

### 2. Fig.2复现 (`fig2_flow_fields.py`)
- 创建2D流场可视化
- 比较标量核vs对角核
- 展示导致塌缩的排斥力差异
- 包含详细的核行为分析

### 3. Fig.3复现 (`fig3_marginals.py`)
- 高维L96实验 (n_x=1000)
- 稀疏观测场景 (25%观测)
- 边缘分布分析
- 塌缩现象演示

## 📊 关键结果

### Fig.2: 流场对比
- **场景A**：两维收敛速度相近 → 两核差别不大
- **场景B**：观测维快速收敛，未观测维分散 → 标量核在观测维排斥弱，对角核排斥强

### Fig.3: 边缘分布
- **标量核**：观测维粒子塌缩成线
- **对角核**：观测维保持多样性
- **高维**：1000维L96，25%观测，清楚展示现象

## 🔧 实现细节

### 核心算法 (Hu(2021) Algorithm 1)
```python
# 伪时间积分
for s in range(max_steps):
    # 计算流
    flow = kernel_flow(particles, grads, B, alpha, kernel_type)
    
    # 自适应步长
    step_size = adaptive_step_size(flow_strength, prev_strength, step_size)
    
    # 更新粒子
    particles += step_size * flow
    
    # 更新梯度 (非线性观测)
    grads = compute_gradients(observation, obs_indices, obs_noise_cov)
```

### 关键方程

**标量核流：**
```
f_s(x) = (1/N) * B * Σ_j [k(x_j,x) * ∇_j log p(x_j|y) + ∇_j · k(x_j,x)]
```

**对角矩阵值核流：**
```
f_s(x) = (1/N) * B * Σ_j [K(x_j,x) * ∇_j log p(x_j|y) + ∇_j · K(x_j,x)]
```

其中K是对角的，K^(a)(x,z) = exp(-0.5 * (x^(a)-z^(a))² / (α*σ_a²))

### 局地化
- 高斯局地化：exp(-d² / (2*r_in²))
- 默认半径：r_in = 4
- 只保留3*r_in邻域的协方差

## 📈 性能特征

### 计算复杂度
- **每步**：O(N²d)，其中N=粒子数，d=维数
- **内存**：O(Nd + d²)用于粒子和协方差
- **收敛**：通常20-100伪时间步

### 可扩展性
- **测试**：高达1000维
- **粒子**：20-100粒子典型
- **观测**：25%观测比例效果良好

## 🎛️ 关键参数

| 参数 | 描述 | 典型范围 | 默认值 |
|------|------|----------|--------|
| `alpha` | 核宽度 | [0.01, 0.1] | 0.05 |
| `r_in` | 局地化半径 | [2, 8] | 4.0 |
| `n_particles` | 粒子数 | [10, 100] | 20 |
| `obs_ratio` | 观测比例 | [0.1, 0.5] | 0.25 |
| `max_steps` | 最大伪时间步 | [50, 200] | 100 |

## 🔍 故障排除

### 常见问题
1. **收敛问题**：减小alpha或增加max_steps
2. **内存问题**：减少n_particles或使用更小维度
3. **数值不稳定**：在协方差矩阵中添加正则化

### 性能提示
1. **局地化**：高维时必需
2. **自适应步长**：改善收敛
3. **核选择**：稀疏观测场景下对角核更鲁棒

## 📚 参考文献

1. **Hu, C.-C., & van Leeuwen, P.J. (2021)**. A particle flow filter for high-dimensional system applications. *QJRMS*.

2. **Pulido, M., & van Leeuwen, P.J. (2019)**. Sequential Monte Carlo with kernel embedded mappings. *Journal of Computational Physics*.

3. **van Leeuwen, P.J. (2022)**. Particle Filters and Flows. *NCEO Training Materials*.

## 🤝 贡献

本实现严格遵循Hu(2021)的规范。如需扩展或修改，请参考原论文并保持与核心算法的兼容性。

## 📄 许可证

本实现用于研究和教育目的。使用此代码时请引用Hu(2021)。