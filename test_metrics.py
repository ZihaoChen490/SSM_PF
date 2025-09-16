#!/usr/bin/env python3
import numpy as np

def MSE(pred, true):
    return np.mean((pred-true)**2)

def MAE(pred, true):
    return np.mean(np.abs(pred-true))

# 测试正常情况
pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
true = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
mse = MSE(pred, true)
mae = MAE(pred, true)
print(f"Normal case: MSE={mse}, MAE={mae}")

# 测试有NaN的情况
pred_nan = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
true_nan = np.array([1.1, 2.1, np.nan, 4.1, 5.1])
pred_clean = np.nan_to_num(pred_nan, nan=0.0)
true_clean = np.nan_to_num(true_nan, nan=0.0)
mse_clean = MSE(pred_clean, true_clean)
mae_clean = MAE(pred_clean, true_clean)
print(f"NaN case: MSE={mse_clean}, MAE={mae_clean}")

# 测试使用nanmean
mse_nanmean = float(np.nanmean((pred_nan - true_nan) ** 2))
mae_nanmean = float(np.nanmean(np.abs(pred_nan - true_nan)))
print(f"nanmean case: MSE={mse_nanmean}, MAE={mae_nanmean}")
