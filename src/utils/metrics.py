import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))

def MSE(pred, true):
    # Compute the squared differences.
    s1 = (pred - true) ** 2
    # print('s1 shape:', s1.shape)
    
    # # If s1 is 2D, print each row:
    # if s1.ndim == 2:
    #     print("Printing s1 row by row:")
    #     for i, row in enumerate(s1):
    #         print(f"Row {i}: {row}")
    # else:
    #     # Otherwise print the entire array.
    #     print("s1:", s1)
    
    # # Compute max and mean.
    # max_val = s1.max()
    mean_val = np.mean(s1)
    # print('Max squared difference:', max_val)
    # print('Mean squared error:', mean_val)
    # plot_max_error_line(pred, true, np.unravel_index(np.argmax(s1), s1.shape))
    # # Find the flat index of the maximum value.
    # flat_idx = np.argmax(s1)
    # # If s1 has more than one dimension, convert it to multi-index.
    # if s1.ndim > 1:
    #     idx = np.unravel_index(flat_idx, s1.shape)
    #     print("Max value occurs at index (multi-index):", idx)
    #     # Print the entire row (line) containing the maximum.
    #     print("Row containing max value:", s1[idx[0], :])
    # else:
    #     print("Max value occurs at index:", flat_idx)
    
    return mean_val

import matplotlib.pyplot as plt
def plot_max_error_line(pred, true, max_idx):
    """
    Plot the full time series (for a given sample and channel) for both predictions and true values.
    
    Args:
        pred (np.ndarray): Prediction array of shape (B, T, C) or (B, T) if channel is 1.
        true (np.ndarray): Ground truth array of the same shape as pred.
        max_idx (tuple): Multi-index (i, j, k) indicating where the maximum squared error occurs.
                         For example: (sample_index, time_index, channel). If pred/true are 2D,
                         max_idx can be (i, j).
    """
    # If pred or true are 2D (i.e. shape [B, T]) but a three-index was passed, adjust:
    if pred.ndim == 2 and len(max_idx) == 3:
        max_idx = max_idx[:2]
    
    sample_idx = max_idx[0]
    # For 3D arrays, assume time axis is axis 1 and channel is axis 2.
    if pred.ndim == 3:
        time_series_pred = pred[sample_idx, :, max_idx[2]]
        time_series_true = true[sample_idx, :, max_idx[2]]
    else:
        # If already 2D, then simply:
        time_series_pred = pred[sample_idx, :]
        time_series_true = true[sample_idx, :]
    
    T = len(time_series_pred)
    time_axis = np.arange(T)
    
    # Compute squared errors for annotation.
    squared_errors = (time_series_pred - time_series_true) ** 2
    max_error_value = squared_errors[max_idx[1]]
    
    # Create the plot.
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time_axis, time_series_true, label="True", color='green', linewidth=2)
    ax.plot(time_axis, time_series_pred, label="Predicted", color='orange', linewidth=2)
    
    # Mark the time index where the maximum error occurs.
    ax.axvline(max_idx[1], color='red', linestyle='--', linewidth=2,
               label=f"Max error @ t={max_idx[1]}\nError={max_error_value:.2f}")
    

    # Optionally add a title and legend.
    ax.set_title(f"Sample {sample_idx}, Channel {max_idx[2] if pred.ndim==3 else 0}", fontsize=18)
    ax.legend(fontsize=14)
    
    filename = f"temp/max_error_sample_{max_idx[0]}_time_{max_idx[1]}_channel_{max_idx[2] if pred.ndim==3 else 0}.png"
    plt.savefig(str(filename), bbox_inches="tight")

def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe
