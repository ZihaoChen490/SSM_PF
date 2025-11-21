# Part 1: 经典滤波到粒子流

## 文件结构
- `part1_core.py`: 核心算法实现（KF、PF、SSM、工具函数）
- `part1_demo.py`: 演示脚本（KF演示、PF演示、实验）
- `README.md`: 本说明文件

## 快速开始

```bash
# 激活环境
source ../tsdiff310/bin/activate

# KF演示：生成LGSSM数据，运行KF，绘制结果（含专业评价指标）
python part1_demo.py kf --seed 0 --T 200 --xd 4 --yd 2 --use-joseph

# PF演示：1D随机游走+观测，运行PF，绘制ESS和权重
python part1_demo.py pf --seed 0 --T 60 --N 1000 --obs-noise 0.7 --trans-noise 1.0

# KF实验：生成数据，运行KF，保存表格
python part1_demo.py run_kf --seed 0 --T 200 --xd 4 --yd 2

# PF实验：生成数据，运行PF，保存图表
python part1_demo.py run_pf --seed 0 --T 50 --N 512

# 对比实验：Joseph vs Naive更新的数值稳定性对比
python part1_demo.py compare --seed 0 --T 200 --xd 4 --yd 2 --small-r

# Joseph更新与条件数专业演示
python part1_demo.py joseph --seed 42 --T 150 --xd 3 --yd 2
```

## 输出
- 图表保存在 `docs/figs/` 下
- 表格保存在 `docs/tables/` 下
- 控制台打印 RMSE 与关键指标

## 核心算法
- **KF**: 多维卡尔曼滤波，支持Joseph更新
- **PF**: 标准粒子滤波，log-weights、ESS、多项式重采样
- **SSM**: LGSSM和SV模型数据生成

## 专业评价指标
- **最优性**: RMSE、MAE、覆盖率、NIS、NLL
- **数值稳定性**: 对称性误差、最小特征值、PSD违规、条件数
- **Joseph vs Naive**: 数值稳定性对比分析
- **可视化**: NIS曲线、覆盖率条形图、稳定性分析图、创新分析图


