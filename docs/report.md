# 粒子滤波与可微粒子滤波项目报告

## 项目概述

本项目实现了从经典滤波到粒子流，再到可微粒子滤波的完整pipeline，包含21个子问题，涵盖：

1. **经典滤波**：KF、EKF、UKF、PF
2. **粒子流**：EDH、LEDH、KPFF、SPF
3. **可微粒子滤波**：DPF、OT-Sinkhorn、PF-PF

## 项目结构

```
src/
  filters/     # 经典滤波器
    kf.py      # Kalman Filter
    ekf.py     # Extended Kalman Filter  
    ukf.py     # Unscented Kalman Filter
    pf.py      # Particle Filter
  flows/       # 粒子流方法
    edh.py     # Eulerian Descriptor Hamiltonian
    ledh.py    # Localized EDH
    kpff.py    # Kernel Particle Flow Filter
    spf.py     # Stochastic Particle Flow
    pf_pf.py   # Particle Flow - Particle Filter
  dpf/         # 可微粒子滤波
    soft.py    # Soft Resampling
    ot_sinkhorn.py # OT-Sinkhorn Resampling
  utils/       # 工具函数
    ssm.py     # 状态空间模型
    metrics.py # 评估指标
    seed.py    # 随机种子管理
    plots.py   # 绘图工具
    profiling.py # 性能分析
exp/           # 实验脚本
  run_*.py     # 各种实验脚本
docs/          # 文档和结果
  figs/        # 图表
  tables/      # 数值结果
```

## 完成状态

### ✅ 已完成 (前3步)

1. **项目结构建立** - 创建了完整的目录结构和三个最小脚本
2. **SSM实现** - 实现了LGSSM和SV模型
3. **PF实现** - 完成了log-weights+ESS的粒子滤波

### 🔄 进行中

4. **滤波器对比** - 正在实现KF、EKF、UKF的对比实验

### ⏳ 待完成

5-21. 其余子问题按照两周计划逐步完成

## 实验结果

### 子问题 1.a: KF实验结果
- RMSE: [待运行]
- MAE: [待运行]
- 协方差与理论一致性: [待验证]

### 子问题 5: PF实验结果  
- ESS曲线: [待生成]
- 权重直方图: [待生成]
- 重采样事件: [待记录]

### 子问题 6: 滤波器对比
- 性能对比表: [待生成]
- 内存使用: [待记录]

## 下一步计划

按照两周完成顺序：
- **Day 1-2**: 完成KF、PF实验，生成基础图表
- **Day 3-4**: 实现EKF/UKF，完成三法对比
- **Day 5-6**: 实现LEDH和PF-PF
- **Day 7-8**: 实现KPFF
- **Day 9-10**: 实现DPF和OT-Sinkhorn
- **Day 11-12**: 实现SPF和消融实验
- **Day 13-14**: 整理报告和最终结果

## 技术要点

### 数值稳定性
- 使用log-weights避免权重下溢
- Joseph形式更新协方差矩阵
- 条件数监控和调整

### 性能优化
- 批量处理粒子
- 内存使用监控
- GPU加速支持

### 可重现性
- 固定随机种子
- 参数记录
- 版本控制

## 结论

[待完成所有实验后填写]
