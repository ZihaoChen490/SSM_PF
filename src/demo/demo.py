# Add the repository root to sys.path
import os 
import sys
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
    
import gradio as gr
import random
from pathlib import Path
from model_loader import load_model, load_datasets, load_config

from inference import diffusion_inference, run_demo_sample
from training import resume_training
from  visualization import plot_diffusion_evolution, plot_noisy_vs_denoised, plot_forecast_vs_groundtruth, plot_diffusion_steps


import numpy as np

# Load configuration and model
cfg = load_config("config/uncond/train_traffic.yaml")
cfg.wandb.name="traffic_ud2_pred192" 
cfg.pretrain_epochs=500 
cfg.max_epochs=1000 
cfg.load_pretrain_epochs=500 
cfg.num_samples=100 
cfg.prediction_length=192
cfg.use_lags=True 
cfg.use_features=False 
cfg.diffusion_mode = "traditional"
cfg.sampler="ddpm" 
cfg.sampler_params.scale=1.0

model, device = load_model(cfg)

# (Optional) Prepare training DataLoader using your project's dataset utilities.
# For this demo, we'll assume you have a function to create the DataLoader:
# from src.utils.data_utils import create_train_loader
# train_loader = create_train_loader(cfg)
# For illustration, we set train_loader to None.

train_loader, test_loader = load_datasets(cfg)

def predict(dataset_split: str, sample_index: int, diffusion_steps: int):
    # Select the appropriate DataLoader based on user choice.
    loader = train_loader if dataset_split == "Train" else test_loader

    # Get a batch from the loader.
    batch = next(iter(loader))
    batch["future_time_feat"]=None
    # Extract the sample at the given index from the batch.
    # Here we assume that the batch is a dict with keys like "past_target", "future_target",
    # "past_observed_values", "feat_static_cat", "feat_static_real", "past_time_feat", and "future_time_feat".
    ground_truth = batch["past_target"]
    
    
    # Run the diffusion process on this sample to get outputs.
    forward_latents, reverse_latents, predicted_output = run_demo_sample(model, batch, diffusion_steps)
    
    # Generate visualization figures from the outputs.
    fig_forward = plot_diffusion_evolution(forward_latents, model, sample_idx=sample_index, channel=0)
    fig_reverse = plot_diffusion_steps(reverse_latents, model, sample_idx=sample_index, channel=0)
    fig_latent = plot_noisy_vs_denoised(reverse_latents, model)
    fig_compare = plot_forecast_vs_groundtruth(predicted_output, ground_truth)

    return fig_forward, fig_reverse, fig_latent, fig_compare




# 3. Create Gradio interface components
dataset_dropdown = gr.Dropdown(choices=["Train", "Test"], label="Dataset Split", value="Test")
sample_slider = gr.Slider(minimum=0, maximum=len(test_loader)-1, step=1, value=0, label="Sample Index")
steps_slider = gr.Slider(minimum=1, maximum=min(100, model.timesteps-1), step=1, value=min(50, model.timesteps-1), label="Diffusion Steps")

# 4. Launch the Gradio interface with our components and prediction function
demo_interface = gr.Interface(
    fn=predict,
    inputs=[dataset_dropdown, sample_slider, steps_slider],
    outputs=[
        gr.Plot(label="Forward Diffusion Evolution"),
        gr.Plot(label="Reverse Diffusion Steps"),
        gr.Plot(label="Noisy vs Denoised Latent"),
        gr.Plot(label="Forecast vs Ground Truth")
    ],
    title="Diffusion Model Interactive Demo",
    description="Visualize the reverse diffusion process on a traffic dataset example."
)
demo_interface.launch()
