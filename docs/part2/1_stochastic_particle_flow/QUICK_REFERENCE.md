# Part 2.1: 快速参考 (Quick Reference)

## 问题 (a): 复现 Dai (2022) 主要结果

### 必须生成的图表

| 图表 | 内容 | 状态 | 文件位置 |
|------|------|------|----------|
| **Fig. 2(a-d)** | β*(λ), e(λ), u*(λ), R_stiff(λ) | ✅ 完成 | `dai2022_figs.py` |
| **Table I** | RMSE, tr(P) 对比 (20 MC) | ⚠️ 待实现 | 需创建 |
| **Fig. 3** | 计算时间对比 | ⚠️ 待实现 | 需创建 |
| **Fig. 4** | Example 2 场景图 | ⚠️ 待实现 | `dai2022_example2.py` |
| **Fig. 5(a-d)** | Example 2: 位置/速度/加速度 RMSE + 时间 | ⚠️ 待实现 | `dai2022_example2.py` |

---

## 实施步骤
```bash
cd tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22

# 1. 实现 Table I 生成脚本
# 2. 实现 Fig. 3 生成脚本  
# 3. 实现 Example 2 实验脚本 (Fig. 4 & Fig. 5)
```

---

## 关键代码位置

### 已存在
- ✅ `a_main_results_dai22/dai2022_figs.py` - Fig. 2
- ✅ `a_main_results_dai22/stochastic_flows.py` - 核心流实现
- ✅ `part1/2_deterministic_kernel_flows/a_edh_ledh_pfpf/` - LEDH PF-PF 参考

### 需要创建
- ⚠️ `a_main_results_dai22/generate_table1.py` - Table I
- ⚠️ `a_main_results_dai22/generate_fig3.py` - Fig. 3
- ⚠️ `a_main_results_dai22/dai2022_example2.py` - Fig. 4 & Fig. 5

---

## 回答结构模板

```
## Part 2.1(a): 复现 Dai (2022) 主要结果

### 1. Example 1: 2-D Bearings-Only
- Fig. 2(a-d): [插入图表]
- Table I: [插入表格]
- Fig. 3: [插入图表]

### 2. Example 2: 9-D CV 模型
- Fig. 4: [场景图]
- Fig. 5(a-d): [性能对比]

### 3. 总结
[分析结果]
```

---

## 优先级

**优先级** (按顺序实现):
1. Table I - Example 1 性能对比
2. Fig. 3 - 计算时间对比
3. Fig. 4 - Example 2 场景图
4. Fig. 5(a-d) - Example 2 性能对比

