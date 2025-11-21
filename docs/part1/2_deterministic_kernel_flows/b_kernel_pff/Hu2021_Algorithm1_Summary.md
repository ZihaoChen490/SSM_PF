# Hu(2021) Algorithm 1 详细总结

## 📚 论文信息
**Hu, C.-C., & van Leeuwen, P.J. (2021). A particle flow filter for high-dimensional system applications.** *Quarterly Journal of the Royal Meteorological Society*, 147(738), 2774-2796.

## 🎯 Algorithm 1: 核嵌入粒子流滤波器实现

### 输入参数
- `x_i^0` (i=1,...,N_p): 先验集合成员 (N_x × 1)
- `y`: 观测值 (N_y × 1)  
- `R`: 观测误差协方差 (N_y × N_y)

### 初始化步骤

#### 1. 计算先验统计量
```python
# 集合均值
x_0 = (1/N_p) * Σ(i=1 to N_p) x_i^0  # (N_x × 1)

# 集合扰动矩阵
X = [x_1^0 - x_0, x_2^0 - x_0, ..., x_N_p^0 - x_0]  # (N_x × N_p)

# 先验协方差矩阵
B = (1/(N_p-1)) * X * X^T  # (N_x × N_x)

# 局地化
B = B ◦ C  # 其中C是局地化矩阵，见方程(28)和(29)
```

#### 2. 初始化伪时间
```python
s = 0  # 数据同化的伪时间
```

### 主循环 (repeat until stopping criterion met)

#### 步骤1: 计算梯度
```python
for i = 1, ..., N_p:
    # 模拟观测
    y_i = H(x_i^s)  # (N_y × 1)
    
    # 线性化观测算子
    H_i = dH/dx(x_i^s)  # (N_y × N_x)
    
    # 后验对数梯度
    ∇log p(x_i^s|y) = H_i^T * R^(-1) * (y - y_i) - B^(-1) * (x_i^s - x_0)  # (N_x × 1)
```

#### 步骤2: 计算粒子流 (核心创新)
```python
for d = 1, ..., N_x:  # 对每个维度
    for i = 1, ..., N_p:  # 对每个粒子
        f_s^i(d) = 0  # 第i个粒子第d维的粒子流 (1 × 1)
        
        # 提取第d维分量
        x_i(d) = e(d)^T * x_i^s  # 第d维分量 (1 × 1)
        ∂p/∂x_i(d) = e(d)^T * ∇log p(x_i^s|y)  # 第d维梯度分量 (1 × 1)
        
        for j = 1, ..., N_p:  # 对所有其他粒子
            x_j(d) = e(d)^T * x_j^s  # 第j个粒子第d维分量
            
            # 对角矩阵值核 (方程21)
            K_i,j(d) = exp(-0.5 * (x_i(d) - x_j(d))^2 / (α * B_d,d))  # (1 × 1)
            
            # 核的梯度 (方程23)
            ∂K/∂x_i,j(d) = -(x_i(d) - x_j(d)) / (α * B_d,d) * K_i,j(d)  # (1 × 1)
            
            # 积分部分 (方程6)
            I_f^i(d) = I_f^i(d) + (1/N_p) * (K_i,j(d) * ∂p/∂x_i(d) + ∂K/∂x_i,j(d))  # (1 × 1)
```

#### 步骤3: 更新粒子
```python
for i = 1, ..., N_p:
    # 乘以B得到粒子流 (方程6)
    f_i^s = B * I_f^i  # (N_x × 1)
    
    # 更新粒子位置 (方程7)
    x_i^s = x_i^s + Δs * f_i^s  # (N_x × 1)

# 更新伪时间
s = s + 1
```

### 输出
- `x_i^s` (i=1,...,N_p): 后验集合成员 (N_x × 1)

## 🔑 关键创新点

### 1. 对角矩阵值核
**传统标量核**:
```
k(x,z) = exp(-0.5 * (x-z)^T * A * (x-z))
```

**Hu(2021)对角矩阵值核**:
```
K^(d)(x,z) = exp(-0.5 * (x^(d) - z^(d))^2 / (α * B_d,d))
```

### 2. 逐维计算
- 对每个维度d独立计算核值
- 避免未观测维对观测维的影响
- 防止观测维塌缩现象

### 3. 自适应步长
```python
# 初始步长选择
if observation_type in ["linear", "abs"]:
    Δs_initial = 0.05
elif observation_type in ["square", "exp"]:
    Δs_initial = 0.001

# 自适应调整
if particle_flow_decreases_for_20_steps:
    Δs = Δs * 1.4  # 增大步长
elif particle_flow_increases:
    Δs = Δs / 1.4  # 减小步长
```

## 🎯 核心方程

### 方程6: 粒子流方程
```
f_s(x) = B * ∫ q_s(z) [K(x,z) * ∇_z log p(z|y) + ∇_z · K(x,z)] dz
```

### 方程7: 粒子更新
```
x_s = x_s + Δs * f_s(x_s)
```

### 方程21: 对角矩阵值核
```
K^(d)(x,z) = exp(-0.5 * (x^(d) - z^(d))^2 / (α * B_d,d))
```

### 方程23: 核的梯度
```
∂K^(d)/∂x^(d) = -(x^(d) - z^(d)) / (α * B_d,d) * K^(d)(x,z)
```

## 🔧 实现细节

### 局地化
```python
# 先验协方差局地化 (方程28-29)
B = B ◦ C
C[i,j] = exp(-(i-j)^2 / r_in^2)
```

### 观测算子
- **线性**: H_linear(x) = [x(4), x(8), ..., x(nx)]^T
- **绝对值**: H_abs(x) = [|x(4)|, |x(8)|, ..., |x(nx)|]^T  
- **指数**: H_exp(x) = [exp(x(4)), exp(x(8)), ..., exp(x(nx))]^T
- **平方**: H_square(x) = [x(4)^2, x(8)^2, ..., x(nx)^2]^T

### 实验设置
- **系统**: Lorenz 96 (n_x = 1000, F = 8)
- **观测**: 25% (每4个点观测1个)
- **粒子数**: N_p = 20
- **局地化半径**: r_in = 4
- **时间步长**: Δt = 0.01
- **积分方法**: 4阶Runge-Kutta

## 🎉 主要优势

1. **防止塌缩**: 对角矩阵值核避免观测维塌缩
2. **高维适用**: 适用于1000维系统
3. **非线性观测**: 支持各种非线性观测算子
4. **数值稳定**: 自适应步长确保收敛
5. **物理平衡**: 先验协方差作为预条件器保持动力学平衡

这个算法是Hu(2021)的核心贡献，成功解决了高维稀疏观测场景下的粒子流滤波器塌缩问题。
