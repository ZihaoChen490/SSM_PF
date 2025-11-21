# Part 1 图像说明

## 经典滤波到粒子流 - 图像说明

### 1. LGSSM 生成数据 (`lgssm_generated_data_seed42.png`)
展示了线性高斯状态空间模型(LGSSM)生成的真实状态轨迹和观测数据。该图显示了4维状态向量的前两个分量随时间的变化，以及对应的2维观测数据。数据生成过程遵循标准的线性高斯模型，为后续的卡尔曼滤波和粒子滤波实验提供了基准数据。

### 2. 卡尔曼滤波性能分析 (`kf_performance_naive_seed42.png` 和 `kf_performance_joseph_seed42.png`)
对比了朴素更新和Joseph更新的卡尔曼滤波性能。Joseph更新在数值稳定性方面表现更优，特别是在协方差矩阵更新过程中能够保持正定性，避免数值误差的累积。图中显示了滤波估计与真实状态的对比，以及相应的置信区间。

### 3. 滤波估计对比 (`filtered_vs_predicted_naive_seed42.png` 和 `filtered_vs_predicted_joseph_seed42.png`)
详细展示了朴素更新和Joseph更新方法在状态估计精度上的差异。Joseph更新方法在长期滤波过程中表现出更好的数值稳定性，特别是在协方差矩阵条件数较大的情况下。

### 4. 数值稳定性分析 (`numerical_stability_analysis_seed42.png`)
深入分析了不同更新方法的数值稳定性特征，包括对称性误差、最小特征值、正定违规和条件数等关键指标。该分析揭示了Joseph更新在数值鲁棒性方面的优势。

### 5. 综合性能分析 (`comprehensive_analysis_seed42.png`)
提供了卡尔曼滤波性能的全面评估，包括RMSE、MAE、覆盖率、NIS(归一化创新平方)和负对数似然等专业评价指标。该图展示了滤波算法在不同评价维度上的表现。

### 6. Joseph vs Naive 对比 (`joseph_vs_naive_seed0.png`)
直接对比了Joseph更新和朴素更新方法在相同实验条件下的性能差异，突出了Joseph更新在数值稳定性方面的显著优势。

### 7. 粒子滤波分析 (`pf_ess_seed0.png` 和 `pf_weights_seed0.png`)
展示了粒子滤波中的有效样本大小(ESS)变化和粒子权重分布。ESS曲线反映了粒子退化的程度，而权重分布图显示了重采样前后粒子的分布特征，这些是评估粒子滤波性能的重要指标。
