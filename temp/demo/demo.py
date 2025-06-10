import os
import sys
from pathlib import Path
import random
import re
import numpy as np
import torch
import gradio as gr
import logging
import io

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),  # prints to console
        logging.FileHandler("server.log")  # writes to server.log file
    ]
)

# Use logging.info() or logging.error() in your code instead of print
logging.info("Starting the demo...")
# Add the repository root to sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
from src.utils.train_utils import load_pretrained_model

import pytorch_lightning.utilities.migration.utils as migration_utils

def patched_get_version(checkpoint):
    # Return the stored value if present; otherwise, return your current Lightning version as default.
    return checkpoint.get("pytorch-lightning_version", "1.9.5")

# Apply the patch.
migration_utils._get_version = patched_get_version
from model_loader import load_model, load_datasets, load_config
from inference import diffusion_inference, run_demo_sample, run_demo_sample_with_noise_strategy
from training import run_training  # your training function
from visualization import (
    plot_diffusion_evolution, 
    plot_noisy_vs_denoised, 
    plot_forecast_vs_groundtruth, 
    plot_diffusion_steps, 
    plot_step_metrics
)

# --- Load configuration and model ---
cfg = load_config("configs/exp/pretrain/train_exchange.yaml")
cfg.wandb.name = "exchange_feat1_lags0_0_pred192_context96"
cfg.pretrain_epochs = 500 
cfg.max_epochs = 1000 
cfg.load_pretrain_epochs = 500 
cfg.num_samples = 100 
cfg.prediction_length = 192
cfg.context_length = 96
cfg.use_lags = False 
cfg.use_features = True
cfg.diffusion_mode = "autoregressive"
cfg.sampler = "ddpm" 
save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
mode="pretrain"
diffusion_mode = cfg.diffusion_mode
epoch= cfg.load_pretrain_epochs
if mode == "diffusion":
    ckpt_path = save_dir / f"{mode}_{diffusion_mode}-epoch={epoch:02d}.ckpt"
else:
    ckpt_path = save_dir / f"{mode}-epoch={epoch:02d}.ckpt"
model, device = load_model(cfg, ckpt_path)
# Set the model’s save directory initially.
model.save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name

# --- Prepare DataLoaders and related objects ---
train_loader, test_loader, transformed_data, transformation, training_data, dataset = load_datasets(cfg)

# Global variable holding the model used for inference/training.
global_model = model

# --- Utility Functions for Checkpoints ---
def get_checkpoint_options(save_dir: Path):
    """
    Scan save_dir for checkpoint files matching 'diff_{epoch:03d}.ckpt'
    and return a dict mapping epoch (as string) to the file path.
    """
    if save_dir is None:
        return {}
    ckpt_files = list(save_dir.glob(f"diff_{model.diffusion_mode}_*.ckpt"))
    options = {}
    for file in ckpt_files:
        m = re.search(r"diff_(\w+)_(\d+)\.ckpt", file.name)
        if m:
            # m.group(1) is mode and m.group(2) is epoch.
            epoch = int(m.group(2))
            options[str(epoch)] = str(file)
    sorted_options = dict(sorted(options.items(), key=lambda item: int(item[0])))
    return sorted_options

def get_checkpoint_choices():
    """Return a list of checkpoint epoch strings from the model's save directory."""
    global global_model, cfg
    options = get_checkpoint_options(global_model.save_dir)
    return list(options.keys())

def load_selected_checkpoint(chosen_epoch: str):
    global global_model, device
    print("chosen_epoch:", chosen_epoch)
    if not chosen_epoch:
        return "No checkpoint selected. Please choose a valid epoch from the dropdown."
    global_model = model
    save_dir = global_model.save_dir
    if save_dir is None:
        return "Save directory is not set."
    
    try:
        epoch_int = int(chosen_epoch)
    except Exception as e:
        return f"Error converting checkpoint epoch: {e}"
    
    ckpt_file = Path(save_dir) / f"diff_{global_model.diffusion_mode}_epoch_{epoch_int}.ckpt"
    print("ckpt_file:", ckpt_file)
    if ckpt_file.exists():
        print(f"Reloading model from {ckpt_file}")
        global_model=load_pretrained_model(global_model, ckpt_file, device)
        global_model = global_model.to(device)
        return f"Model reloaded from epoch {chosen_epoch}."
    else:
        return "Checkpoint not found."

def save_current_checkpoint():
    """
    Saves the current model state dictionary to a checkpoint file.
    The file is named 'manual_ckpt_latest.ckpt' in the model's save_dir.
    """
    global global_model
    if global_model.save_dir is None:
        return "Save directory is not set."
    checkpoint_path = global_model.save_dir / f"diff_{global_model.diffusion_mode}_epoch_{int(global_model.current_epoch)-1}.ckpt"
    torch.save(global_model.state_dict(), checkpoint_path)
    return f"Checkpoint saved to {checkpoint_path}"

def refresh_checkpoint_dropdown():
    """
    Refresh the checkpoint dropdown choices by scanning the save directory.
    Returns a Gradio update with the new list of choices.
    """
    choices = get_checkpoint_choices()
    if choices:
        return gr.update(choices=choices, value=choices[0])
    else:
        return gr.update(choices=[], value="")

# --- Define Inference Function ---
def research_predict(dataset_split: str, sample_index: int, diffusion_steps: int, noise_strategy: str):
    """
    Run latent diffusion inference using the global model and return plots.
    """
    try:
        loader = train_loader if dataset_split == "Train" else test_loader
        batch = next(iter(loader))
        ground_truth = batch.get("past_target")  # adjust if necessary
        
        forward_latents, reverse_latents, predicted_output, per_step_metrics = run_demo_sample_with_noise_strategy(
            global_model, batch, diffusion_steps, noise_strategy=noise_strategy
        )
        
        fig_forward = plot_diffusion_evolution(forward_latents, global_model, sample_idx=sample_index, channel=0)
        fig_reverse = plot_diffusion_steps(reverse_latents, global_model, sample_idx=sample_index, channel=0)
        fig_latent = plot_noisy_vs_denoised(forward_latents[0], reverse_latents[-1], global_model, sample_idx=sample_index, channel=0)
        fig_compare = plot_forecast_vs_groundtruth(predicted_output, ground_truth, sample_idx=sample_index, channel=0)
        fig_metrics = plot_step_metrics(per_step_metrics)
        
        return fig_forward, fig_reverse, fig_latent, fig_compare, fig_metrics
    except Exception as e:
            import traceback
            error_text = traceback.format_exc()
            print("Error in inference:", error_text)
            return "Error occurred. Check server logs.", None, None, None, None



# --- Define Training Function ---
import concurrent.futures

def start_model_training(diff_epochs: int, lr_value: float):
    global global_model, cfg, training_data, transformation, dataset, test_loader

    # Update config with user-specified epochs and learning rate.
    cfg.max_epochs = diff_epochs
    cfg.lr = lr_value  # assume run_training uses cfg.lr

    # Set up a StringIO stream to capture logging output.
    log_stream = io.StringIO()
    # Get the root logger (or specify a particular logger if desired).
    logger = logging.getLogger()  
    # Create a stream handler that writes to the log_stream.
    stream_handler = logging.StreamHandler(log_stream)
    stream_handler.setLevel(logging.INFO)
    # Optionally, set a formatter.
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    try:
        # Run training.
        run_training(cfg, global_model, training_data, transformation, dataset, test_loader)
        
        # Reload the final checkpoint.
        ckpt_path = global_model.save_dir / f"diff_{global_model.diffusion_mode}_epoch_{str(int(cfg.max_epochs)-1)}.ckpt"
        if ckpt_path.exists():
            logger.info(f"Reloading model from {ckpt_path}")
            global_model=load_pretrained_model(global_model, ckpt_path, device)
            global_model = global_model.to(device)
        else:
            logger.info("Checkpoint not found; using current model")
        
        logger.info("Training finished successfully and model reloaded!")
    except Exception as e:
        logger.exception("Training failed!")
    
    # Flush and get the captured log output.
    stream_handler.flush()
    training_log = log_stream.getvalue()
    # Remove our stream handler so it doesn’t duplicate logs.
    logger.removeHandler(stream_handler)
    
    return training_log



# --- Create Gradio Interface Components ---
with gr.Blocks() as demo:
    with gr.Tabs():
        # --- Inference Tab ---
        with gr.TabItem("Inference"):
            with gr.Row():
                inf_dataset = gr.Dropdown(choices=["Train", "Test"], label="Dataset Split", value="Test")
                inf_sample = gr.Slider(minimum=0, maximum=len(test_loader)-1, step=1, value=0, label="Sample Index")
            with gr.Row():
                inf_steps = gr.Slider(minimum=1, maximum=min(100, global_model.timesteps-1), step=1, value=min(50, global_model.timesteps-1), label="Diffusion Steps")
                inf_noise_strategy = gr.Dropdown(choices=["Standard Gaussian", "Scaled Gaussian", "Alternative Noise"], label="Noise Injection Strategy", value="Standard Gaussian")
            inf_run_btn = gr.Button("Run Inference")
            with gr.Row():
                out1 = gr.Plot(label="Forward Diffusion Evolution")
                out2 = gr.Plot(label="Reverse Diffusion Steps")
            with gr.Row():
                out3 = gr.Plot(label="Noisy vs Denoised Latent")
                out4 = gr.Plot(label="Forecast vs Ground Truth")
            with gr.Row():
                out5 = gr.Plot(label="Error Metrics per Diffusion Step")
            
            inf_run_btn.click(
                fn=research_predict,
                inputs=[inf_dataset, inf_sample, inf_steps, inf_noise_strategy],
                outputs=[out1, out2, out3, out4, out5]
            )
        
        # --- Training Tab ---
        with gr.TabItem("Training"):
            with gr.Row():
                train_epochs = gr.Number(label="Diffusion Training Epochs", value=cfg.max_epochs, precision=0)
                train_lr = gr.Number(label="Learning Rate", value=cfg.lr, precision=6)
            train_btn = gr.Button("Start Training")
            train_log = gr.Textbox(label="Training Log")
            train_btn.click(
                fn=start_model_training,
                inputs=[train_epochs, train_lr],
                outputs=train_log
            )
            with gr.Row():
                checkpoint_dropdown_ui = gr.Dropdown(choices=get_checkpoint_choices(), label="Available Checkpoints (Epoch)", value=(get_checkpoint_choices()[0] if get_checkpoint_choices() else ""))
                load_ckpt_btn = gr.Button("Load Selected Checkpoint")
                refresh_ckpt_btn = gr.Button("Refresh Checkpoint List")
            ckpt_status_ui = gr.Textbox(label="Checkpoint Load Status")
            load_ckpt_btn.click(fn=load_selected_checkpoint, inputs=checkpoint_dropdown_ui, outputs=ckpt_status_ui)
            refresh_ckpt_btn.click(fn=refresh_checkpoint_dropdown, inputs=[], outputs=checkpoint_dropdown_ui)
            # New: Button to manually save the current checkpoint.
            save_ckpt_btn = gr.Button("Save Current Checkpoint")
            save_status_ui = gr.Textbox(label="Checkpoint Save Status")
            save_ckpt_btn.click(fn=save_current_checkpoint, inputs=[], outputs=save_status_ui)

demo.launch(share=True)
