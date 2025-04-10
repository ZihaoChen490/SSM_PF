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

from inference import diffusion_inference, run_demo_sample, run_demo_sample_with_noise_strategy
from training import resume_training
from  visualization import plot_diffusion_evolution, plot_noisy_vs_denoised, plot_forecast_vs_groundtruth, plot_diffusion_steps, plot_step_metrics


import numpy as np

# Load configuration and model
cfg = load_config("config/uncond/train_exchange.yaml")
cfg.wandb.name="exchange_feat0_lags0_0_pred192"
cfg.pretrain_epochs=2000 
cfg.max_epochs=1000 
cfg.load_pretrain_epochs=2000 
cfg.num_samples=100 
cfg.prediction_length=192
cfg.use_lags=False 
cfg.use_features=False 
cfg.diffusion_mode = "traditional"
cfg.sampler="ddpm" 
cfg.sampler_params.scale=1.0

model, device = load_model(cfg)

# Prepare training and test DataLoaders
train_loader, test_loader = load_datasets(cfg)

def research_predict(dataset_split: str, sample_index: int, diffusion_steps: int, noise_strategy: str):
    """
    A modified prediction function for research on different noise strategies.
    
    The idea is to use a fixed (pretrained and frozen) encoder/decoder.
    For the latent diffusion process, we compare different methods of adding noise.
    The available strategies include:
      - "Standard Gaussian": Use the standard forward diffusion noise (default).
      - "Scaled Gaussian": Multiply the noise by a scaling factor (e.g. 0.8).
      - "Alternative Noise": (Optional) Use an alternative noise injection (e.g. Beta noise).
    
    In addition, we compute per-step metrics (e.g. MAE, MSE) over the denoising trajectory.
    """
    # Select the appropriate DataLoader based on user choice.
    loader = train_loader if dataset_split == "Train" else test_loader

    # Get a batch from the loader.
    batch = next(iter(loader))
    # If there are any extra features for future time steps, clear them.
    batch["future_time_feat"] = None
    
    # Assume the ground truth for the forecast is available.
    # (You might use a field like "future_target" if available.)
    ground_truth = batch.get("past_target")  # adjust as needed
    
    # Run the diffusion process using a modified inference function that supports noise_strategy.
    # This function is assumed to call different forward processes based on noise_strategy.
    # It should return:
    #  - forward_latents: latent representations in the forward process
    #  - reverse_latents: latents for each denoising step 
    #  - predicted_output: final forecast output (decoded)
    #  - per_step_metrics: a dictionary or array of metrics (e.g. MSE, MAE) computed at each denoising step.
    forward_latents, reverse_latents, predicted_output, per_step_metrics = run_demo_sample_with_noise_strategy(
        model, batch, diffusion_steps, noise_strategy=noise_strategy
    )
    
    # Generate visualization figures from the outputs.
    fig_forward = plot_diffusion_evolution(forward_latents, model, sample_idx=sample_index, channel=0)
    fig_reverse = plot_diffusion_steps(reverse_latents, model, sample_idx=sample_index, channel=0)
    fig_latent = plot_noisy_vs_denoised(forward_latents[0], reverse_latents[-1], model, sample_idx=sample_index, channel=0)
    fig_compare = plot_forecast_vs_groundtruth(predicted_output, ground_truth, sample_idx=sample_index, channel=0)
    fig_metrics = plot_step_metrics(per_step_metrics)  # new: plot of error metrics vs. diffusion step

    # You can also log other numerical metrics if desired.
    return fig_forward, fig_reverse, fig_latent, fig_compare, fig_metrics


# Create Gradio interface components.
dataset_dropdown = gr.Dropdown(
    choices=["Train", "Test"], 
    label="Dataset Split", 
    value="Test"
)
sample_slider = gr.Slider(
    minimum=0, 
    maximum=len(test_loader)-1, 
    step=1, 
    value=0, 
    label="Sample Index"
)
steps_slider = gr.Slider(
    minimum=1, 
    maximum=min(100, model.timesteps-1), 
    step=1, 
    value=min(50, model.timesteps-1), 
    label="Diffusion Steps"
)
# New: Dropdown for Noise Injection Strategy.
noise_strategy_dropdown = gr.Dropdown(
    choices=["Standard Gaussian", "Scaled Gaussian", "Alternative Noise"],
    label="Noise Injection Strategy",
    value="Standard Gaussian"
)

demo_interface = gr.Interface(
    fn=research_predict,
    inputs=[
        gr.Dropdown(choices=["Train", "Test"], label="Dataset Split", value="Test"),
        gr.Slider(minimum=0, maximum=10, step=1, value=0, label="Sample Index"),  # Update maximum based on test_loader length
        gr.Slider(minimum=1, maximum=100, step=1, value=50, label="Diffusion Steps"),
        gr.Dropdown(choices=["Standard Gaussian", "Scaled Gaussian", "Alternative Noise"], label="Noise Injection Strategy", value="Standard Gaussian")
    ],
    outputs=[
        gr.Plot(label="Forward Diffusion Evolution"),
        gr.Plot(label="Reverse Diffusion Steps"),
        gr.Plot(label="Noisy vs Denoised Latent"),
        gr.Plot(label="Forecast vs Ground Truth"),
        gr.Plot(label="Error Metrics per Diffusion Step")
    ],
    title="Research Demo: Noise Injection in Latent Diffusion for Forecasting",
    description=(
        "This demo allows you to compare different noise injection strategies in a latent diffusion model with fixed encoder/decoder. "
        "Select a noise strategy to see how it influences the denoising evolution and forecasting performance."
    )
)

def start_model_training():
    from model_loader import load_config
    from training import run_training
    # Load the configuration.
    cfg = load_config("config/uncond/train_traffic.yaml")
    # Optionally adjust cfg for further training.
    cfg.do_pretrain = False
    run_training(cfg)
    return "Training finished successfully!"

train_interface = gr.Interface(
    fn=start_model_training,
    inputs=[],
    outputs="text",
    title="Diffusion Model Training",
    description="Click the button to start training (fine-tuning) the diffusion model."
)

with gr.Blocks() as demo:
    with gr.Tabs():
        # Inference Tab
        with gr.TabItem("Inference"):
            with gr.Row():
                dataset_dropdown = gr.Dropdown(
                    choices=["Train", "Test"], 
                    label="Dataset Split", 
                    value="Test"
                )
                sample_slider = gr.Slider(
                    minimum=0, 
                    maximum=len(test_loader)-1, 
                    step=1, 
                    value=0, 
                    label="Sample Index"
                )
            with gr.Row():
                steps_slider = gr.Slider(
                    minimum=1, 
                    maximum=min(100, model.timesteps-1), 
                    step=1, 
                    value=min(50, model.timesteps-1), 
                    label="Diffusion Steps"
                )
                noise_strategy_dropdown = gr.Dropdown(
                    choices=["Standard Gaussian", "Scaled Gaussian", "Alternative Noise"],
                    label="Noise Injection Strategy",
                    value="Standard Gaussian"
                )
            run_button = gr.Button("Run Inference")
            with gr.Row():
                output1 = gr.Plot(label="Forward Diffusion Evolution")
                output2 = gr.Plot(label="Reverse Diffusion Steps")
            with gr.Row():
                output3 = gr.Plot(label="Noisy vs. Denoised Latent")
                output4 = gr.Plot(label="Forecast vs Ground Truth")
            with gr.Row():
                output5 = gr.Plot(label="Error Metrics per Diffusion Step")
            
            run_button.click(
                fn=research_predict, 
                inputs=[dataset_dropdown, sample_slider, steps_slider, noise_strategy_dropdown],
                outputs=[output1, output2, output3, output4, output5]
            )
            
        # Training Tab
        with gr.TabItem("Training"):
            train_button = gr.Button("Start Training")
            training_log = gr.Textbox(label="Training Log")
            train_button.click(
                fn=start_model_training, 
                inputs=[], 
                outputs=training_log
            )

demo.launch(share=True)