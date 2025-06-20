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
from einops import rearrange, repeat

# Add the repository root to sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
# --- Load configuration and model ---
cfg = load_config("configs/exp/pretrain/train_ETTh1.yaml")
cfg.data.dataset="ETTh1"
cfg.pretrain_epochs = 22 
cfg.max_epochs = 1000 
cfg.load_pretrain_epochs = 21 
cfg.num_samples = 100 
cfg.data.prediction_length = 96
cfg.data.context_length = 96
features = "M"
cfg.seed=12
cfg.wandb.name = f"{cfg.data.dataset}_pred{cfg.data.prediction_length}_cont{cfg.data.context_length}_s{cfg.seed}_{features}"
cfg.use_lags = False 
cfg.use_features = True
cfg.diffusion_mode = "autoregressive"
cfg.sampler = "ddpm" 
cfg.device_config.device="cuda:7"
cfg.device_config.devices='0'
cfg.device_config.gpu=0
cfg.model.params.enc_in=1
cfg.model.params.c_out=1
cfg.num_channels=1
cfg.data.batch_size=32
cfg.precision_mode="float64"
save_dir = Path.cwd() / cfg.log_dir
mode="pretrain"
cfg.wandb.enable=False
diffusion_mode = cfg.diffusion_mode
epoch= cfg.load_pretrain_epochs
if cfg.precision_mode == "float64":
    # make all new float tensors default to torch.float64
    torch.set_default_dtype(torch.float64)
    logging.info("🐍 Using torch.float64 as default dtype")

if mode == "diffusion":
    ckpt_path = save_dir / "diffusion" / f"{mode}_{diffusion_mode}-epoch={epoch:02d}.ckpt"
else:
    ckpt_path = save_dir / "pretrain" / f"{mode}-epoch={epoch:02d}.ckpt"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),  # prints to console
        logging.FileHandler(f"{save_dir}/server.log")  # writes to server.log file
    ]
)

# Use logging.info() or logging.error() in your code instead of print
logging.info("Starting the demo...")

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

model, device = load_model(cfg, ckpt_path)
# Set the model’s save directory initially.
model.save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
exp = Exp_Long_Term_Forecast(cfg)
# --- Prepare DataLoaders and related objects ---
train_dataset, train_loader = exp._get_data("train")
val_dataset, val_loader = exp._get_data("val")
test_dataset, test_loader = exp._get_data("test")
# Global variable holding the model used for inference/training.
global_model = model


def preprocess_batch(raw_batch, cfg):
    """
    raw_batch is (bx, by, bxm, bym), each of shape
      bx: [B, L, C], by: [B, P, C],
      bxm: [B, L, F], bym: [B, P, F] or None
    
    Returns:
      bx:    [B*chan, L, 1]
      by:    [B*chan, P, 1]
      feats: [B*chan, (L+P), F+1]  or None if use_features=False
    """
    bx, by, bxm, bym = raw_batch
    B, L, C = bx.shape
    P       = by.shape[1]

    # 1) Merge batch & channel dims for the time‐series
    if cfg.num_channels == 1:
        bx = rearrange(bx, "B L chan -> (B chan) L 1")
        by = rearrange(by, "B P chan -> (B chan) P 1")
    else:
        # if C>1, you might want to flatten channel into batch too:
        bx = rearrange(bx, "B L chan -> (B chan) L 1")
        by = rearrange(by, "B P chan -> (B chan) P 1")
    print(f"[DEBUG] bxm shape: {bxm.shape}, bym shape: {bym.shape}")
    # 2) Build your features + mask
    if not cfg.use_features or bxm is None:
        feats = None
    else:
        # concatenate any pre‐extracted features
        feats = torch.cat([bxm, bym], dim=1)   # [B, L+P, F]
        
        # build the 0/1 mask as extra feature‐channel
        ctx_mask = torch.ones((B, L, 1), device=feats.device, dtype=feats.dtype)
        ftr_mask = torch.zeros((B, P, 1), device=feats.device, dtype=feats.dtype)
        mask_feat = torch.cat([ctx_mask, ftr_mask], dim=1)  # [B, L+P, 1]

        # now cat along the feature‐axis
        feats = torch.cat([feats, mask_feat], dim=2)       # [B, L+P, F+1]
        print(f"[DEBUG] feats shape: {feats.shape}")
        # if you flattened channels into the batch axis, tile features too
        if cfg.num_channels == 1:
            feats = repeat(feats, "B T F -> (B chan) T F", chan=C)
            print(f"[DEBUG] feats after repeat shape: {feats.shape}")
        # # finally flatten if num_channels==1 as well
        # feats = rearrange(feats, "B T F -> (B chan) T F")

    return bx, by, feats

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

def load_selected_checkpoint(selection: str):
    # selection is like "conditional:diffusion-conditional-epoch=07.ckpt"
    kind, stem = selection.split(":", 1)
    path = save_dir / (kind if kind!="pretrain" else "pretrain") / (stem + ".ckpt")
    if not path.exists():
        return f"❌ {path} not found"
    global_model = load_pretrained_model(global_model, path, device)
    return f"✅ Loaded {path.name}"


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

def get_checkpoint_choices(mode: str):
    ckpts = []
    base = save_dir / mode
    if mode == "diffusion":
        # scan subfolders for each diffusion type
        for sub in ["conditional", "autoregressive"]:
            d = base / sub
            if d.exists():
                for f in sorted(d.glob("*.ckpt")):
                    # label them like “conditional:epoch=05”
                    ckpts.append(f"{sub}:{f.stem}")
    else:
        # pretrain or finetune
        if base.exists():
            for f in sorted(base.glob("*.ckpt")):
                ckpts.append(f"pretrain:{f.stem}")
    return ckpts

def refresh_checkpoint_dropdown(mode: str):
    return get_checkpoint_choices(mode)

# --- Define Inference Function ---
def research_predict(dataset_split: str,
                     sample_index: int,
                     diffusion_steps: int,
                     noise_strategy: str):
    """
    Run latent-diffusion inference using the global_model.
    Returns 5 matplotlib figures (forward, reverse, latent, compare, metrics)
    or an error message plus four None’s.
    """
    try:
        loader = train_loader if dataset_split == "Train" else test_loader
        raw_batch = next(iter(loader))
        bx, by, feats  = preprocess_batch(raw_batch, cfg)
        print(f"[DEBUG] x shape: {bx.shape}, t0 shape:, feats shape: {feats.shape if feats is not None else None}")

        model_dtype = global_model.dtype

        # unpack exactly as the new validation_step signature
        # build the ground truth for plotting
        ground_truth = torch.cat([bx, by], dim=1).cpu().numpy()
        # call the updated sampler
        (fwd_latents,
         rev_latents,
         pred_output,
         per_step_metrics) = run_demo_sample_with_noise_strategy(
            global_model,
            bx, by, feats ,
            diffusion_steps,
            noise_strategy=noise_strategy
        )

        # now build your figures
        fig_forward = plot_diffusion_evolution(fwd_latents,
                                               global_model,
                                               sample_idx=sample_index,
                                               channel=0)
        fig_reverse = plot_diffusion_steps(rev_latents,
                                           global_model,
                                           sample_idx=sample_index,
                                           channel=0)
        fig_latent = plot_noisy_vs_denoised(fwd_latents[0],
                                            rev_latents[-1],
                                            global_model,
                                            sample_idx=sample_index,
                                            channel=0)
        fig_compare = plot_forecast_vs_groundtruth(pred_output,
                                                   ground_truth,
                                                   sample_idx=sample_index,
                                                   channel=0)
        fig_metrics = plot_step_metrics(per_step_metrics)

        return fig_forward, fig_reverse, fig_latent, fig_compare, fig_metrics

    except Exception:
        import traceback
        tb = traceback.format_exc()
        print("Error in inference:", tb)
        # Gradio will render the string as text
        return f"Error occurred:\n{tb}", None, None, None, None

@torch.no_grad()
def extract_gmm_stats(raw_batch, noise_strategy="Standard Gaussian"):
    """
    Returns the GMM parameters (pi, mu, log_var) for the given batch.
    raw_batch should be (bx, by, bxm, bym).
    """
    bx, by, feats = preprocess_batch(raw_batch, cfg)
    t0 = torch.zeros(bx.shape[0], dtype=torch.long, device=device)
    # full unpack of encoder
    _, pi, mu, log_var, _ = global_model.encoder(bx, t0, features=feats)
    return pi.cpu(), mu.cpu(), log_var.cpu()

import matplotlib.pyplot as plt

def plot_mixture_weights(pi):
    fig, ax = plt.subplots()
    ax.bar(range(pi.shape[1]), pi[0].numpy())
    ax.set_title("Mixture Weights π")
    return fig

def plot_latent_stats(mu, log_var):
    m = mu[0].numpy()
    s = np.exp(0.5 * log_var[0].numpy())
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4,6))
    im1 = ax1.imshow(m, aspect="auto"); ax1.set_title("μ")
    plt.colorbar(im1, ax=ax1)
    im2 = ax2.imshow(s, aspect="auto"); ax2.set_title("σ")
    plt.colorbar(im2, ax=ax2)
    return fig

# --- Define Training Function ---
import concurrent.futures

def start_model_training(mode: str, diff_epochs: int, lr_value: float):
    # now accepts “mode” from the UI
    global global_model, cfg, training_data, transformation, dataset, test_loader

    # update config
    cfg.max_epochs = diff_epochs
    cfg.lr = lr_value
    cfg.mode = mode  # tell your train() which mode to run

    # proceed as before...
    exp.train(mode=mode)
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
        exp.train(mode="pretrain")    
        # Reload the final checkpoint.
        ckpt_path = save_dir / "pretrain" / f"{mode}-epoch={epoch:02d}.ckpt"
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


# --- New wrapper for Inference-only (forecast vs GT) ---
def inference_forecast(dataset_split: str,
                        sample_index: int,
                        diffusion_steps: int,
                        noise_strategy: str):
    # reuse your research_predict but keep only the compare plot
    _, _, _, fig_compare, _ = research_predict(dataset_split,
                                               sample_index,
                                               diffusion_steps,
                                               noise_strategy)
    return fig_compare

# --- New wrapper for full Diffusion Process visuals ---
def diffusion_process_plots(dataset_split: str,
                            sample_index: int,
                            diffusion_steps: int,
                            noise_strategy: str):
    # reuse research_predict but extract the four diffusion plots
    fig_forward, fig_reverse, fig_latent, _, fig_metrics = research_predict(
        dataset_split, sample_index, diffusion_steps, noise_strategy
    )
    return fig_forward, fig_reverse, fig_latent, fig_metrics


# --- Create Gradio Interface Components ---
with gr.Blocks() as demo:
    with gr.Tabs():
        # --- Inference Tab ---
        with gr.TabItem("Inference"):
            with gr.Row():
                inf_dataset = gr.Dropdown(choices=["Train", "Test"], label="Dataset Split", value="Test")
                inf_sample = gr.Slider(minimum=0, maximum=len(test_dataset)-1, step=1, value=0, label="Sample Index")
            with gr.Row():
                inf_steps = gr.Slider(minimum=1, maximum=min(100, global_model.timesteps-1), step=1, value=min(50, global_model.timesteps-1), label="Diffusion Steps")
                inf_noise_strategy = gr.Dropdown(choices=["Standard Gaussian", "Scaled Gaussian", "Alternative Noise"], label="Noise Injection Strategy", value="Standard Gaussian")
            inf_run_btn = gr.Button("Run Inference")
            # --- GMM Stats Section ---
            gr.Markdown("#### Inspect GMM encoder stats")
            stats_btn = gr.Button("Show GMM Stats")
            out_pi    = gr.Plot(label="Mixture Weights π")
            out_stats = gr.Plot(label="Latent Means & σ")

            stats_btn.click(
                    fn=lambda split, sample: extract_gmm_stats(
                        next(iter(train_loader if split=="Train" else test_loader))
                    ),
                    inputs=[inf_dataset, inf_sample],
                    outputs=[out_pi, out_stats]
                )
            # with gr.Row():
            #     out1 = gr.Plot(label="Forward Diffusion Evolution")
            #     out2 = gr.Plot(label="Reverse Diffusion Steps")
            # with gr.Row():
            #     out3 = gr.Plot(label="Noisy vs Denoised Latent")
            #     out4 = gr.Plot(label="Forecast vs Ground Truth")
            # with gr.Row():
            #     out5 = gr.Plot(label="Error Metrics per Diffusion Step")
            
            # inf_run_btn.click(
            #     fn=research_predict,
            #     inputs=[inf_dataset, inf_sample, inf_steps, inf_noise_strategy],
            #     outputs=[out1, out2, out3, out4, out5]
            # )
                        # only show the final forecast here
            out_forecast = gr.Plot(label="Forecast vs Ground Truth")
            
            inf_run_btn.click(
                    fn=inference_forecast,
                    inputs=[inf_dataset, inf_sample, inf_steps, inf_noise_strategy],
                    outputs=[out_forecast]
                )
        # --- Training Tab ---
        with gr.TabItem("Training"):
            with gr.Row():
                train_mode = gr.Dropdown(
                    choices=["pretrain", "diffusion", "finetune"],
                    value="pretrain",
                    label="Training Mode"
                )
                train_epochs = gr.Number(label="Epochs", value=cfg.max_epochs, precision=0)
                train_lr     = gr.Number(label="Learning Rate", value=cfg.train.learning_rate, precision=6)
            train_btn  = gr.Button("Start Training")
            train_log  = gr.Textbox(label="Training Log")
            train_btn.click(
                fn=start_model_training,
                inputs=[train_mode, train_epochs, train_lr],
                outputs=[train_log]
            )
            with gr.Row():
                checkpoint_mode = gr.Dropdown(
                    choices=["pretrain", "diffusion", "finetune"],
                    value="pretrain",
                    label="Checkpoint Type"
                )
                checkpoint_dropdown_ui = gr.Dropdown(
                    choices=get_checkpoint_choices("pretrain"),
                    label="Available Checkpoints"
                )
                refresh_ckpt_btn = gr.Button("Refresh List")
                load_ckpt_btn = gr.Button("Load Selected Checkpoint")

            refresh_ckpt_btn.click(
                fn=refresh_checkpoint_dropdown,
                inputs=[checkpoint_mode],
                outputs=[checkpoint_dropdown_ui]
            )
            ckpt_status_ui = gr.Textbox(label="Checkpoint Load Status")
            load_ckpt_btn.click(fn=load_selected_checkpoint, inputs=checkpoint_dropdown_ui, outputs=ckpt_status_ui)
            refresh_ckpt_btn.click(fn=refresh_checkpoint_dropdown, inputs=[], outputs=checkpoint_dropdown_ui)
            # New: Button to manually save the current checkpoint.
            save_ckpt_btn = gr.Button("Save Current Checkpoint")
            save_status_ui = gr.Textbox(label="Checkpoint Save Status")
            save_ckpt_btn.click(fn=save_current_checkpoint, inputs=[], outputs=save_status_ui)
        with gr.TabItem("Diffusion Process"):
            gr.Markdown("## Diffusion Process Visualizations")

            # controls
            diff_dataset = gr.Dropdown(
                choices=["Train", "Test"],
                value="Test",
                label="Dataset Split"
            )
            diff_sample = gr.Slider(
                minimum=0,
                maximum=len(test_dataset)-1,
                step=1,
                value=0,
                label="Sample Index"
            )
            diff_steps = gr.Slider(
                minimum=1,
                maximum=min(100, global_model.timesteps-1),
                step=1,
                value=min(50, global_model.timesteps-1),
                label="Number of Diffusion Steps"
            )
            diff_noise = gr.Dropdown(
                choices=["Standard Gaussian", "Scaled Gaussian", "Alternative Noise"],
                value="Standard Gaussian",
                label="Noise Strategy"
            )
            diff_btn = gr.Button("Run Diffusion")

            # placeholders for the four diffusion plots
            diff_fwd    = gr.Plot(label="Forward Diffusion Evolution")
            diff_rev    = gr.Plot(label="Reverse Diffusion Steps")
            diff_latent = gr.Plot(label="Noisy vs Denoised Latent")
            diff_err    = gr.Plot(label="Error Metrics per Diffusion Step")

            # hook it up
            diff_btn.click(
                fn=diffusion_process_plots,
                inputs=[diff_dataset, diff_sample, diff_steps, diff_noise],
                outputs=[diff_fwd, diff_rev, diff_latent, diff_err]
            )

demo.launch(share=True)
