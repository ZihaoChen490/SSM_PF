# Question (b): Dai Optimized Flow for PF-PF

## 概述

本目录包含问题 (b) 的实现：将 Dai (2022) 的优化随机粒子流作为 Li (2017) PF-PF 的 proposal，并与 LEDH proposal 对比。

## 文件说明

- **`pfpf_dai_optimized.py`**: 
  - `DaiOptimizedFlowProposal`: 使用优化同伦路径 β*(λ) 的随机粒子流
  - `LEDHProposal`: LEDH proposal（基线）
  - `GenericPFPF`: 通用 PF-PF 框架

- **`pfpf_comparison.py`**: 
  - 运行 Monte Carlo 对比实验
  - 对比 LEDH PF-PF 和 Dai 优化流 PF-PF

- **`generate_comparison_figs.py`**: 
  - 生成对比图表（RMSE、时间、ESS）

## 使用方法

### 1. 运行对比实验

```bash
cd tutorial/part2/1_stochastic_particle_flow/b_pfpf_proposal_swap
python pfpf_comparison.py
```

**参数**:
- `n_mc=20`: Monte Carlo 运行次数
- `T=50`: 时间步数
- `n_particles=500`: 粒子数

**输出**:
- 控制台输出统计结果
- `pfpf_comparison_data.npz`: 原始数据（用于生成图表）

### 2. 生成对比图表

```bash
python generate_comparison_figs.py
```

**注意**: 需要先运行 `pfpf_comparison.py` 生成数据文件。

**输出**:
- `rmse_comparison.png`: RMSE 对比
- `time_comparison.png`: 计算时间对比
- `ess_comparison.png`: ESS 对比（诊断）
- `comparison_composite.png`: 综合对比图

## 实验设置

- **场景**: Example 1 (2-D bearings-only tracking)
- **粒子数**: 500
- **Monte Carlo 运行**: 20 次
- **对比方法**:
  - LEDH PF-PF (Li 2017) - 基线
  - Dai 优化流 PF-PF (Dai 2022)

## 预期结果

### RMSE
- LEDH: ~X.XX ± Y.YY
- Dai 优化流: ~X.XX ± Y.YY (改善 Z%)

### 计算时间
- LEDH: ~X.XX s
- Dai 优化流: ~X.XX s (开销 +Z%)

### ESS
- LEDH: ~XXX
- Dai 优化流: ~XXX (通常更高，表示更好的粒子质量)

## 注意事项

1. **计算时间**: 20 次 MC 运行可能需要 10-20 分钟
2. **随机种子**: 每个 MC 运行使用不同的种子以确保独立性
3. **数值稳定性**: 使用了正则化来确保数值稳定性

## 故障排除

如果遇到问题：

1. **导入错误**: 确保 `a_main_results_dai22` 目录中的文件可访问
2. **数据文件未找到**: 先运行 `pfpf_comparison.py`
3. **数值不稳定**: 尝试减少粒子数或调整正则化参数

