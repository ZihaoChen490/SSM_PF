# Table I 和 Fig. 3 生成说明

## 概述

这两个脚本用于生成 Dai (2022) Example 1 的 Table I 和 Fig. 3：

- **Table I**: 性能对比（RMSE 和 tr(P)）
- **Fig. 3**: 计算时间对比

## 使用方法

### 1. 生成 Table I

```bash
cd tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22
python generate_table1.py
```

**输出**:
- `table1_results.txt`: 表格文本文件
- `table1_data.npz`: 原始数据（用于 Fig. 3）

**运行时间**: 约 5-10 分钟（20 次 Monte Carlo 实验）

### 2. 生成 Fig. 3

```bash
python generate_fig3.py
```

**注意**: 需要先运行 `generate_table1.py` 生成数据文件。

**输出**:
- `fig3_computing_time.png`: 柱状图版本
- `fig3_computing_time_boxplot.png`: 箱线图版本（备选）

## 实验设置

- **Monte Carlo 运行次数**: 20
- **粒子数**: 500
- **流步数**: 20
- **对比方法**:
  - Baseline: β(λ) = λ (线性同伦)
  - Optimal: β*(λ) (优化同伦，通过 BVP 求解)

## 预期结果

### Table I
- Baseline RMSE: ~X.XX ± Y.YY
- Optimal RMSE: ~X.XX ± Y.YY (改善 Z%)
- Baseline tr(P): ~X.XX ± Y.YY
- Optimal tr(P): ~X.XX ± Y.YY (改善 Z%)

### Fig. 3
- Baseline 计算时间: ~0.5s
- Optimal 计算时间: ~0.6s
- 额外开销: ~0.11s (~22%)

## 注意事项

1. **随机种子**: 每个 MC 运行使用不同的种子以确保独立性
2. **计算时间**: 实际时间可能因硬件而异
3. **数值稳定性**: 使用了正则化来确保数值稳定性

## 故障排除

如果遇到问题：

1. **导入错误**: 确保 `dai2022_figs.py` 在同一目录下
2. **数据文件未找到**: 先运行 `generate_table1.py`
3. **数值不稳定**: 尝试增加正则化参数或减少步数

