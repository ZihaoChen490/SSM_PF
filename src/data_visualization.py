import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
import random
import numpy as np
from pathlib import Path
def debug_plot(x, x_recon, batch_idx, recon_loss, sample_idx=0, ax=None, max_channels=4):
    """
    Enhanced debug plot for comparing original and reconstructed signals.
    
    Parameters:
      x:         torch.Tensor, shape [B, T, C] or [B, T]
      x_recon:   torch.Tensor, same shape as x
      batch_idx: int
      recon_loss: float (or tensor.item()), the reconstruction loss value
      sample_idx: index of the sample within the batch to plot
      ax:        matplotlib Axes or list of Axes to plot on; if None, a new figure is created.
      max_channels: int, maximum number of channels to plot
      
    Returns:
      If ax is None, returns the created figure; otherwise, returns the ax.
    """
    # Convert to CPU numpy arrays
    original = x[sample_idx].detach().cpu().numpy()
    reconstructed = x_recon[sample_idx].detach().cpu().numpy()

    # Ensure shape is [T, C] even if a single channel
    if original.ndim == 1:
        original = original[:, None]
        reconstructed = reconstructed[:, None]
    T, C = original.shape  # T = time, C = channels

    C_to_plot = min(C, max_channels)

    # If an axis (or list of axes) is provided, use it; otherwise create new ones.
    if ax is None:
        fig, axes = plt.subplots(C_to_plot, 1, figsize=(8, 2 * C_to_plot), sharex=True)
        if C_to_plot == 1:
            axes = [axes]
    else:
        # If a single axis is provided and we have more than one channel, 
        # you might want to pass a list of axes.
        if not isinstance(ax, (list, tuple)):
            axes = [ax]
        else:
            axes = ax

    for i in range(C_to_plot):
        current_ax = axes[i]
        time_axis = np.arange(T)
        current_ax.plot(time_axis, original[:, i], label=f"Original (chan {i})", linestyle='-', color='blue')
        current_ax.plot(time_axis, reconstructed[:, i], label=f"Reconstruction (chan {i})", linestyle=':', color='orange')
        current_ax.legend()
        current_ax.set_title(f"Batch {batch_idx}, Sample {sample_idx}, channel {i}, loss={recon_loss:.4f}")
    
    if ax is None:
        return fig
    else:
        return axes






def plot_train_stats(df: pd.DataFrame, y_keys=None, skip_first_epoch=True):
    if skip_first_epoch:
        df = df.iloc[1:, :]
    if y_keys is None:
        y_keys = ["train_loss", "valid_loss"]

    fix, ax = plt.subplots(1, 1, figsize=(6.5, 4))
    for y_key in y_keys:
        sns.lineplot(
            ax=ax,
            data=df,
            x="epochs",
            y=y_key,
            label=y_key.replace("_", " ").capitalize(),
        )
    ax.legend()
    ax.set_ylabel("Loss")
    ax.set_xlabel("Epoch")
    plt.show()



def plot_dataset_samples(dataset, num_samples=5,save_dir="./", name="Datasets_Overview"):
    """
    Plot a few samples from a GluonTS dataset.
    
    Parameters:
    -----------
    dataset : iterable
        A GluonTS dataset. Each item should be a dictionary containing at least a "target"
        key with a time series (e.g., a numpy array or list) and optionally a "start" key.
    num_samples : int, optional
        The number of random samples to plot (default is 5).
    """
    # Randomly select samples (if the dataset is large)
    dataset = list(dataset)
    if len(dataset) < num_samples:
        num_samples = len(dataset)
    sample_indices = random.sample(range(len(dataset)), num_samples)
    
    # Create the plots
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3*num_samples), sharex=True)
    
    # Ensure axes is a list even if num_samples==1.
    if num_samples == 1:
        axes = [axes]
    
    for ax, idx in zip(axes, sample_indices):
        sample = dataset[idx]
        target = sample["target"]
        
        # Create a time axis. If the sample has a "start" key with a datetime,
        # you might want to convert it to a proper time axis. Here, we simply use indices.
        time_axis = range(len(target))
        
        ax.plot(time_axis, target, marker='o', linestyle='-')
        ax.set_title(f"Sample index {idx}")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Value")
    
    plt.tight_layout()
    # Save plot
    plot_path = f"{save_dir}/{name}_Datasets.png"
    plt.savefig(plot_path)
    # plt.show()  


def plot_first(data_loader, wandb_logger,save_dir,name="Samples",past_length=None):
    # Assuming 'data_loader' is your dataloader, and the first sample can be extracted like this
    try:
        first_batch = next(iter(data_loader))
        #print('first batch key',[key for key in first_batch.keys()])
        # Extract relevant data
        past_target = first_batch["past_target"].cpu().numpy()
        future_target = first_batch["future_target"].cpu().numpy()
        forecast_start = first_batch["forecast_start"]
    except:
        #print('Not dataloader, try treat it as pandas')
        forecasts,past_target = data_loader[0], data_loader[1]
        first_batch_forecasts = list(forecasts)[0]
        future_target = first_batch_forecasts.samples
        #print('first_batch_forecasts',first_batch_forecasts)
        #print('first_batch_tss', len(past_target))
        forecast_start = [first_batch_forecasts.start_date for i in range(5)]
    #batch_size = past_target.shape[0]
    # Loop through each sample in the batch
    for i in range(1,5):
        # Extract for the i-th sample
        past_series = past_target[i].squeeze()
        future_series = future_target[i]
        forecast_start_time = forecast_start[i].to_timestamp()  # Convert Period to Timestamp
        if past_length is None:
            # Generate time indices
            past_length = len(past_series)
        future_length = len(future_series)
        past_time_index = pd.date_range(
            start=forecast_start_time - pd.Timedelta(hours=past_length),
            periods=past_length,
            freq="h"
        )
        future_time_index = pd.date_range(
            start=forecast_start_time,
            periods=future_length,
            freq="h"
        )

        # Combine past and future time series
        combined_time_index = past_time_index.append(future_time_index)
        combined_series = pd.concat([pd.Series(past_series), pd.Series(future_series)])

        # Plot the time series
        plt.figure(figsize=(12, 6))
        plt.plot(past_time_index, past_series, label="Past Target", color="blue")
        plt.plot(future_time_index, future_series, label="Future Target", color="orange")
        plt.axvline(x=forecast_start_time, color="red", linestyle="--", label="Forecast Start")
        plt.title(f"{name }{i+1}: Time Series (Past and Future Targets)")
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.grid()

        # Save plot to a local file
        plot_path =  f"{save_dir}/{name}_{i+1}.png"
        plt.savefig(plot_path)
        plt.close()

        # Log the plot to WandB
        if wandb_logger is not None:
            wandb_logger.experiment.log({
                f"{name }{i+1}: Time Series": wandb.Image(plot_path)
            })
        #print(f'{name} de future_length is', future_length)


def plot_batch_segments(full_series, batch_samples, title="Time Series with Batch Segments"):
    """
    Visualize the full time series and overlay the segments corresponding to a batch of samples.
    
    Parameters
    ----------
    full_series : numpy.ndarray
        The full time series (1D array) representing the complete data.
    batch_samples : list of dict
        A list of samples (each sample is a dict) where each sample must have:
          - "global_start_idx": int, the start index in the full_series
          - "target": numpy.ndarray, the sample’s data (a segment of the full_series)
    title : str
        The title of the plot.
    """
    T = len(full_series)
    plt.figure(figsize=(12, 6))
    
    # Plot the full time series as a faint background.
    plt.plot(np.arange(T), full_series, color='lightgray', label="Full Time Series")
    
    # Overlay each batch sample.
    for i, sample in enumerate(batch_samples):
        start = sample["global_start_idx"]
        seg = sample["target"]  # assuming this is a NumPy array
        end = start + len(seg)
        
        # Plot the segment with a distinct color.
        plt.plot(np.arange(start, end), seg, label=f"Batch Sample {i}", linewidth=2)
        
        # Mark the start with a green dashed line and annotate.
        plt.axvline(start, color='green', linestyle='--', linewidth=1)
        plt.text(start, seg[0], f"start {start}", color='green',
                 fontsize=8, rotation=90, verticalalignment='bottom')
        
        # Mark the end with a red dashed line and annotate.
        plt.axvline(end, color='red', linestyle='--', linewidth=1)
        plt.text(end, seg[-1], f"end {end}", color='red',
                 fontsize=8, rotation=90, verticalalignment='top')
    
    plt.title(title)
    plt.xlabel("Global Time Index")
    plt.ylabel("Value")
    plt.legend(loc='best')
    plt.tight_layout()
    plt.show()

import numpy as np

def plot_latent_correlation(original, latent, title="Correlation between Input and Latent Channels"):
    """
    original: numpy array of shape (T,) representing the input sequence.
    latent: numpy array of shape (D, T) representing latent feature maps over time.
    """
    D = latent.shape[0]
    correlations = np.zeros(D)
    for d in range(D):
        correlations[d] = np.corrcoef(original, latent[d])[0, 1]
    
    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(D), correlations)
    plt.xlabel("Latent Dimension")
    plt.ylabel("Correlation Coefficient")
    plt.title(title)
    plt.ylim([-1, 1])
    plt.show()

def plot_frequency_comparison(original, latent_channel, title="Frequency Spectrum Comparison"):
    """
    original: numpy array of shape (T,)
    latent_channel: numpy array of shape (T,) from one latent channel
    """
    fft_original = np.fft.fftshift(np.fft.fft(original))
    fft_latent = np.fft.fftshift(np.fft.fft(latent_channel))
    magnitude_orig = np.abs(fft_original)
    magnitude_latent = np.abs(fft_latent)
    
    freq_axis = np.linspace(-0.5, 0.5, len(original))
    
    plt.figure(figsize=(10, 4))
    plt.plot(freq_axis, np.log1p(magnitude_orig), label="Input Spectrum")
    plt.plot(freq_axis, np.log1p(magnitude_latent), label="Latent Spectrum")
    plt.xlabel("Normalized Frequency")
    plt.ylabel("Log Magnitude")
    plt.title(title)
    plt.legend()
    plt.show()
    
from sklearn.decomposition import PCA

def plot_latent_pca(latent, title="PCA of Latent Features"):
    """
    latent: numpy array of shape (T, D) or (D, T); ensure it's arranged with samples (time steps) as rows.
    """
    # If latent is (D, T), transpose it to (T, D)
    if latent.shape[0] < latent.shape[1]:
        latent = latent.T
    pca = PCA(n_components=2)
    latent_2d = pca.fit_transform(latent)
    
    plt.figure(figsize=(6,6))
    plt.scatter(latent_2d[:, 0], latent_2d[:, 1], s=2, alpha=0.7)
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()

def plot_series_with_windows(full_series, past_indices, future_indices, title="Time Series Window", freq=None, save_dir=None, wandb_log=False):
    """
    Plots the full_series with highlighted past and future windows.
    Returns the figure object.
    """
    # Create a time axis (adjust if using dates)
    time_axis = np.arange(len(full_series))
    
    past_start, past_end = past_indices
    future_start, future_end = future_indices

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(time_axis, full_series, label="Full Series", color="black")
    ax.axvspan(past_start, past_end + 1, color="blue", alpha=0.3, label="Past Window")
    ax.axvspan(future_start, future_end + 1, color="red", alpha=0.3, label="Future Window")
    ax.set_xlabel("Time Index")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend()

    # Optionally save the figure if save_dir is provided (for static images)
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        output_path = save_dir / f"{title.replace(' ', '_')}.png"
        fig.savefig(output_path)
        #print(f"Figure saved to {output_path}")

    return fig
def plot_full_series_with_batch_segments(full_series_dict, batch_samples, 
                                         title="Full Series with Batch Segments",
                                         freq="D", save_dir="./", 
                                         wandb_log=True):
    """
    可视化多个时间序列，并叠加显示批次样本窗口在完整序列中的位置。
    
    参数：
      full_series_dict: dict，将 item_id 映射到完整时间序列（1D NumPy 数组）
      batch_samples: list，样本字典列表，每个样本必须包含：
                     - "item_id": 标识该序列的 ID
                     - "window_start_idx": 窗口在完整序列中的起始相对索引
                     - "past_target": 窗口数据（如果多通道，取第1通道）
                     - "start": 原始起始日期（用于计算日期）
      freq: 数据频率（例如 "D"）
    """
    num_samples = len(batch_samples)
    fig, axs = plt.subplots(num_samples, 1, figsize=(12, 4 * num_samples), squeeze=False)
    
    for i, sample in enumerate(batch_samples):
        ax = axs[i, 0]
        item_id = sample.get("item_id", f"item_{sample.get('start', 'unknown')}")
        if item_id not in full_series_dict:
            raise ValueError(f"Item ID {item_id} not found in full_series_dict.")
        full_series = full_series_dict[item_id]
        T = len(full_series)
        
        # 绘制完整序列
        ax.plot(np.arange(T), full_series, color='lightgray', label="Full Series")
        
        # 使用窗口起始索引，而非 global_start_idx
        window_start = sample.get("window_start_idx", 0)
        seg = np.asarray(sample["past_target"]).squeeze()
        if seg.ndim != 1:
            seg = seg[:, 0]
        window_length = len(seg)
        window_end = window_start + window_length
        
        ax.plot(np.arange(window_start, window_end), seg, label="window data", linewidth=2)
        ax.axvline(window_start, color='green', linestyle='--', linewidth=1)
        ax.axvline(window_end, color='red', linestyle='--', linewidth=1)
        
        # 计算窗口对应的日期：假设 sample["start"] 为完整序列起始日期
        raw_start = sample.get("start", None)
        if raw_start is not None:
            if isinstance(raw_start, pd.Period):
                start_ts = raw_start.to_timestamp()
            else:
                start_ts = pd.Timestamp(raw_start)
            offset = pd.tseries.frequencies.to_offset(freq)
            window_start_date = start_ts + offset * window_start
            window_end_date = start_ts + offset * (window_end - 1)
            ax.text(window_start, float(seg[0]),
                    f"start: {window_start_date.strftime('%Y-%m-%d')}",
                    color='green', fontsize=8, rotation=90, verticalalignment='bottom')
            ax.text(window_end, float(seg[-1]),
                    f"end: {window_end_date.strftime('%Y-%m-%d')}",
                    color='red', fontsize=8, rotation=90, verticalalignment='top')
        else:
            ax.text(window_start, float(seg[0]), f"start: {window_start}", color='green',
                    fontsize=8, rotation=90, verticalalignment='bottom')
            ax.text(window_end, float(seg[-1]), f"end: {window_end}", color='red',
                    fontsize=8, rotation=90, verticalalignment='top')
        
        ax.set_title(f"Item: {item_id} | windows: {window_start} - {window_end}")
        ax.set_xlabel("Global index")
        ax.set_ylabel("Value")
        ax.legend(loc='best')
    
    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    if wandb_log:
        wandb.log({"window_positions": wandb.Image(fig)})
        plt.close(fig)
    else:
        output_path = Path(save_dir) / "window_positions.png"
        plt.savefig(output_path)
        plt.close(fig)

def pad_frame_to_multiple(frame, multiple=16):
    h, w = frame.shape[:2]
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    pad_h = new_h - h
    pad_w = new_w - w
    # Distribute padding equally on top/bottom and left/right
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    padded_frame = np.pad(frame, ((top, bottom), (left, right), (0, 0)), mode='constant', constant_values=0)
    return padded_frame


def plot_past_and_predicted(
    past_targets: list,
    pred_targets: list,
    pred_forecasts: list,
    num_series_to_plot: int = 5,
    save_dir: str = "./",
    name: str = "past_and_predicted_comparison",
    wandb_logger=None
):
    """
    Plot past targets and predicted targets for comparison.

    Parameters
    ----------
    past_targets : list
        List of past target sequences.
    pred_targets : list
        List of predicted target sequences.
    num_series_to_plot : int
        Number of series to plot.
    save_dir : str
        Directory to save the plots.
    name : str
        Base name for the plot files.
    """
    import os
    plot_dir = Path(save_dir) / "pretrain_plots"
    os.makedirs(plot_dir, exist_ok=True)
    
    # print('num_series_to_plot',num_series_to_plot)
    # print('len(past_targets)',len(past_targets))
    # print('len(pred_targets)',len(pred_targets))
    # print('len(pred_forecasts)',len(pred_forecasts))
    for i in range(min(len(past_targets), num_series_to_plot)):
        past = pd.Series(past_targets[i], name="Past Target")
        pred = pd.Series(
            pred_targets[i],
            name="Predicted Target",
            index=range(len(past), len(past) + len(pred_targets[i])),
        )
        
        # Combine past and predicted for visualization
        combined_series = pd.concat([past, pred])
        print('combined_series',combined_series.shape)
        # Plot
        plt.figure(figsize=(12, 6))
        plt.plot(combined_series, label="Combined Series")
        plt.axvline(len(past) - 1, color="red", linestyle="--", label="Prediction Start")
        plt.scatter(past.index, past, label="Past Target", color="blue", marker="o")
        plt.scatter(pred.index, pred, label="Predicted Target", color="blue", marker="x")
        # Plot the forecast lines available in pred_forecasts[i]
        num_forecasts = pred_forecasts[i].shape[0]  # Number of forecast samples available
        print('num_forecasts',num_forecasts)
        for j in range(num_forecasts):
            plt.scatter(pred.index, pred_forecasts[i][j], label=f"Forecast line {j+1}", marker="x")
        plt.title(f"Past and Predicted Targets for Series {i + 1}")
        plt.xlabel("Time Steps")
        plt.ylabel("Value")
        plt.legend()
        plt.grid()

        # Save plot
        plot_path = f"{plot_dir}/{name}_series_{i + 1}.png"
        plt.savefig(plot_path)
        plt.close()

        print(f"Saved plot for series {i + 1} to {plot_path}")
        # Log the plot to WandB
        if wandb_logger is not None:
            wandb_logger.experiment.log({
                f"{name }{i+1}: Time Series": wandb.Image(plot_path)
            })
# def collect_trajectory(env, policy, max_steps=256, render=False):
#     """Collect a trajectory using the given policy."""
#     # Reset the environment
#     state = env.reset()
#     trajectory = [state]
#     done = False
#     steps = 0
#     while not done and steps < max_steps:
#         # Get the action from the policy
#         action = policy(state)
#         # Take a step in the environment
#         state, _, done, _ = env.step(action)
#         trajectory.append(state)
#         steps += 1
#     return np.array(trajectory)


# def trajectory_to_image(trajectory: np.ndarray, title=None, image_size=(800, 400)) -> np.ndarray:
#     """Convert a trajectory to an image showing selected dimensions over sequence length."""
#     # print('trajectory',trajectory.shape)
#     if trajectory.ndim == 1:
#         trajectory = trajectory.reshape(1, -1)
#     selected_dims=[0,3,5]
#     if len(selected_dims) > trajectory.shape[0]:
#         selected_dims = list(range(trajectory.shape[0]))
#     #print('selected_dims',selected_dims)
#     # Define colors for each selected dimension
#     colors = ['red', 'green', 'blue', 'purple', 'orange', 'cyan']
#     # Ensure the selected_dims list has at most 3 dimensions
#     # Create a figure and attach it to a canvas
#     fig, axes = plt.subplots(len(selected_dims), 1, figsize=(image_size[0] / 100, image_size[1] / 100), dpi=100)
#     canvas = FigureCanvasAgg(fig)
#     fig.tight_layout(pad=0.5)
#     seq_length = trajectory.shape[1]
#     #print('trajectory',trajectory.shape,'seq_length',seq_length)
#     for idx, dim in enumerate(selected_dims):
#         ax = axes[idx] if len(selected_dims) > 1 else axes
#         ax.plot(np.arange(seq_length), trajectory[dim, :], label=f'Dim {dim+1}', color=colors[idx])
#         ax.set_xlim(0, seq_length)
#         dim_min = np.min(trajectory[dim, :])
#         dim_max = np.max(trajectory[dim, :])
#         ax.set_ylim(dim_min - 0.15, dim_max + 0.15)
#         #ax.set_ylim(-1, 1)
#         ax.set_ylabel(f'Dim {dim+1}')
#         ax.legend(loc='upper right')
#         ax.margins(0)
#         ax.set_aspect('auto')
#         ax.axis('on')

#     # Add an overall title
#     if title:
#         fig.suptitle(title)

#     # X label only on the bottom subplot
#     axes[-1].set_xlabel('Sequence Length') if isinstance(axes, np.ndarray) else axes.set_xlabel('Sequence Length')

#     # Remove x-axis labels from all but the bottom subplot
#     if isinstance(axes, np.ndarray):
#         for ax in axes[:-1]:
#             ax.label_outer()

#     # Retrieve a view on the renderer buffer
#     canvas.draw()
#     buf = canvas.buffer_rgba()

#     # Convert to a NumPy array
#     X = np.asarray(buf)
#     plt.close()

#     return X

# def latent_trajectory_to_image(trajectory: np.ndarray, title=None, image_size=(800, 400)) -> np.ndarray:
#     """Convert a trajectory to an image with two subplots, each showing different PCA dimensions."""
    
#     # Create a figure and attach it to a canvas
#     fig, axes = plt.subplots(1, 2, figsize=(image_size[0] / 100, image_size[1] / 100), dpi=100)
#     canvas = FigureCanvasAgg(fig)
#     fig.tight_layout(pad=0.5)
    
#     seq_length = trajectory.shape[0]

#     # First subplot: PC1 vs Sequence Length
#     ax1 = axes[0]
#     ax1.plot(np.arange(seq_length), trajectory[:, 0], label='PC 1', color='red')
#     ax1.set_xlim(0, seq_length)
#     ax1.set_ylim(np.min(trajectory[:, 0]) - 1, np.max(trajectory[:, 0]) + 1)
#     ax1.set_ylabel('PC 1')
#     ax1.legend(loc='upper right')
    
#     # Second subplot: PC2 vs Sequence Length
#     ax2 = axes[1]
#     ax2.plot(np.arange(seq_length), trajectory[:, 1], label='PC 2', color='blue')
#     ax2.set_xlim(0, seq_length)
#     ax2.set_ylim(np.min(trajectory[:, 1]) - 1, np.max(trajectory[:, 1]) + 1)
#     ax2.set_ylabel('PC 2')
#     ax2.legend(loc='upper right')

#     # Set up the overall title
#     fig.suptitle(title)
    
#     # Retrieve a view on the renderer buffer
#     canvas.draw()
#     buf = canvas.buffer_rgba()
#     # Convert to a NumPy array
#     X = np.asarray(buf)
#     plt.close()
    
#     return X


# def images_to_video(images: np.ndarray) -> np.ndarray:
#     """Convert a sequence of images to a wandb video."""
#     # We will convert it to a wandb video.
#     images = images.transpose(0, 3, 1, 2)
#     return wandb.Video(images, fps=4)

# def pad_nan_to_target(array, target_length, axis=0, both_side=False):
#     assert array.dtype in [np.float16, np.float32, np.float64]
#     pad_size = target_length - array.shape[axis]
#     if pad_size <= 0:
#         return array
#     npad = [(0, 0)] * array.ndim
#     if both_side:
#         npad[axis] = (pad_size // 2, pad_size - pad_size//2)
#     else:
#         npad[axis] = (0, pad_size)
#     return np.pad(array, pad_width=npad, mode='constant', constant_values=np.nan)