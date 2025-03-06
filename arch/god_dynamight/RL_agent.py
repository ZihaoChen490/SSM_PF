import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from copy import deepcopy
from pathlib import Path
from typing import List, Optional, Tuple
from arch.god_dynamight.LatentConditionModel import god_dynamight_cond
from arch.god_dynamight.LatentRewardModel import LatentRewardModel
from arch.god_dynamight.LatentConsistentModel import god_dynamight,PREDICTION_INPUT_NAMES
import wandb
import matplotlib.pyplot as plt
import numpy as np
# Assume these are defined somewhere:
# - god_dynamight (the base model)
# - DynamightEncoder, TimeSeriesTransformer, DynamightDenoiser, DynamightDisciminator# - Also assume functions like extract, update_ema, etc. are available.

# We add "orig_past_target" to the prediction input names for extra conditioning.
PREDICTION_INPUT_NAMES = PREDICTION_INPUT_NAMES + ["orig_past_target"]

class LatentPolicy(nn.Module):
    """
    Latent policy that outputs parameters for a Gaussian mixture model.
    The policy takes as input the latent state and outputs:
      - pi: mixing coefficients over K components,
      - mu: means for each component,
      - logvar: log variances for each component.
    Then it samples a latent action from the chosen component.
    """
    def __init__(self, latent_dim, action_dim, hidden_dim=128, num_components=5):
        super(LatentPolicy, self).__init__()
        self.num_components = num_components
        self.action_dim = action_dim

        # A backbone that maps the latent state into a hidden representation.
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        # Outputs for the mixture model parameters.
        self.fc_pi = nn.Linear(hidden_dim, num_components)  # Mixing coefficients (unnormalized logits)
        self.fc_mu = nn.Linear(hidden_dim, num_components * action_dim)  # Means for each component
        self.fc_logvar = nn.Linear(hidden_dim, num_components * action_dim)  # Log variances for each component

    def forward(self, latent_state):
        """
        Args:
            latent_state: Tensor of shape [B, latent_dim]
        Returns:
            action: Sampled latent action, shape [B, action_dim]
            pi: Mixing coefficients, shape [B, num_components]
            mu: Means for all components, shape [B, num_components, action_dim]
            logvar: Log variances for all components, same shape as mu.
        """
        B = latent_state.size(0)
        x = self.fc(latent_state)  # [B, hidden_dim]
        # Compute mixing coefficients and normalize them with softmax.
        pi_logits = self.fc_pi(x)  # [B, num_components]
        pi = F.softmax(pi_logits, dim=-1)

        # Compute means and log variances for each component.
        mu = self.fc_mu(x)  # [B, num_components * action_dim]
        mu = mu.view(B, self.num_components, self.action_dim)
        logvar = self.fc_logvar(x)  # [B, num_components * action_dim]
        logvar = logvar.view(B, self.num_components, self.action_dim)

        # Sample a component index for each batch element.
        indices = torch.multinomial(pi, num_samples=1).squeeze(-1)  # [B]
        chosen_mu = mu[torch.arange(B), indices]      # [B, action_dim]
        chosen_logvar = logvar[torch.arange(B), indices]  # [B, action_dim]
        std = torch.exp(0.5 * chosen_logvar)
        eps = torch.randn_like(std)
        action = chosen_mu + eps * std
        return action, pi, mu, logvar
# Now we define our RL extension. This class inherits from god_dynamight_cond and
# adds RL-specific components (a policy network and a latent reward model).
class god_dynamight_cond_RL(god_dynamight_cond):
    def __init__(self, backbone_parameters, timesteps, diffusion_scheduler,
                 context_length, prediction_length, num_feat_dynamic_real=0,
                 num_feat_static_cat=0, num_feat_static_real=0, cardinalities=None,
                 freq=None, normalization="none", use_features=True, use_lags=True,
                 lr=1e-3, init_skip=True, noise_observed=True, action_dim=1):
        # Initialize parent (conditional) model; note pretrain_mode is False for RL.
        super().__init__(backbone_parameters, timesteps, diffusion_scheduler,
                         context_length, prediction_length, num_feat_dynamic_real,
                         num_feat_static_cat, num_feat_static_real, cardinalities,
                         freq, normalization, use_features, use_lags, lr, init_skip,
                         pretrain_mode=False)
        # Assume latent_dim is the dimension output by the encoder (or used in the denoiser)
        latent_dim = 11  # adjust as needed
        self.rl_mode =False
        hidden_dim = 128
        # Add a latent reward model and a latent policy.
        self.latent_reward_model = LatentRewardModel(latent_dim, hidden_dim=128).to(self.device)
        self.policy = LatentPolicy(latent_dim, action_dim, hidden_dim=128).to(self.device)
        self.rl_actor = nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, latent_dim)
                )
    def latent_rl_step(self, x, t, features):
        """
        Compute the latent state, select a continuous RL action, and compute a reward.
        
        The RL actor outputs a continuous action vector that is added to the latent state.
        The modified latent is then decoded, and the reward is defined as the negative reconstruction error.
        
        Args:
            x (torch.Tensor): Input data.
            t (torch.Tensor): Diffusion time step.
            features (torch.Tensor): Additional features.
            
        Returns:
            z_modified (torch.Tensor): The modified latent state.
            action (torch.Tensor): The continuous action chosen by the RL actor.
            reward (torch.Tensor): The computed reward per sample.
        """
        device = next(self.encoder.parameters()).device
        # Get latent representation (assume Gaussian mode for simplicity)
        # Compute latent state from encoder/denoiser
        if self.mode == 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t, features=features)
            latent = mu  # or use a sample from N(mu, exp(0.5*log_var))
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
            latent = torch.gather(mu, 2, comp_idx).squeeze(2)
        # RL actor produces an action vector (of same shape as z_start)
        # Make sure self.rl_actor is defined (e.g., a simple MLP mapping from latent to latent)
        action = self.rl_actor(z_start)  # shape: [B, T, latent_dim]
        # Modify the latent state with the continuous action:
        z_modified = z_start + action

        # Decode the modified latent state
        x_recon = self.decoder(z_modified, features)
        
        # Compute reconstruction error per sample (e.g., mean squared error)
        rec_error = F.mse_loss(x_recon, x, reduction="none")  # shape: [B, T, input_dim]
        # Average over time and features; then take negative to define reward (higher reward for lower error)
        reward = -rec_error.mean(dim=[1, 2])  # shape: [B]
        
        return z_modified, action, reward, x_recon


    def configure_optimizers(self):
        if self.pretrain_mode:
            monitor = "pretrain_loss"
            # Stage 1: Pretraining – optimize encoder, decoder, and discriminator.
            stage1_params = list(self.encoder.parameters()) + list(self.decoder.parameters()) + list(self.discriminator.parameters())
            self.lr = 1e-3
            optimizer = torch.optim.Adam(stage1_params, lr=self.lr)
            total_steps = int(128) * int(self.trainer.max_epochs) // 2
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.5 * self.lr, total_steps=total_steps)
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}

        elif self.rl_mode:
            monitor = "rl_loss"
            # Stage 3: RL training – optimize RL-specific parameters (e.g. policy & reward model).
            stage3_params = list(self.policy.parameters()) + list(self.latent_reward_model.parameters())+ list(self.denoiser.parameters()) + list(self.encoder.parameters()) + list(self.decoder.parameters())
            
            optimizer = torch.optim.Adam(stage3_params, lr=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=int(1e12))
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}

        else:
            monitor = "diffusion_loss"
            # Stage 2: Diffusion training – optimize the denoiser, encoder, and decoder.
            stage2_params = list(self.denoiser.parameters()) + list(self.encoder.parameters()) + list(self.decoder.parameters())
            optimizer = torch.optim.Adam(stage2_params, lr=self.lr)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=int(1e12))
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}


    def training_step(self, data, idx):
        """
        Training step divided into three stages:
        - Pretrain Stage: Optimize autoencoder (encoder, decoder, discriminator).
        - RL Stage: Use the latent RL step to produce actions and rewards.
        - Diffusion Stage: Optimize the denoiser (along with encoder/decoder).
        The mode is chosen via boolean attributes:
        - self.pretrain_mode: If True, run the pretraining stage.
        - self.rl_mode: If True, run the RL stage.
        - Otherwise, run the diffusion stage.
        """
        assert self.training is True

        if self.pretrain_mode:
            # Stage 1: Pretraining of autoencoder and discriminator.
            pretrain_loss = self.autoencoder_training_step(data, idx)
            self.log("pretrain_loss", pretrain_loss)
            return {"loss": pretrain_loss, "pretrain_loss": pretrain_loss}

        elif self.rl_mode:
            #print('rl_mode')
            # Stage 2: RL stage. Extract features, sample a random diffusion time,
            # choose an action, and compute a reward-based loss.
            return self.rl_training_step(data, idx)

        else:
            print('diffusion_training_step')
            # Stage 3: Diffusion training (optimize denoiser, etc.)
            return self.diffusion_training_step(data, idx)


    def rl_training_step(self, data, idx):
        """
        RL training step:
        - Extract features.
        - Sample a random diffusion time step.
        - Compute latent state, choose an action and obtain a reward.
        - Form an RL loss (e.g. negative reward, to be maximized).
        """
        device = next(self.encoder.parameters()).device
        x, _, features = self._extract_features(data)
        # Sample a time step uniformly per batch sample.
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
        latent_state, action, reward, x_recon = self.latent_rl_step(x, t, features)
        
        # For numerical stability, add a term based on the minimal reward.
        min_reward = reward.min().item()
        rl_loss = -torch.mean(reward) + abs(min_reward)
        
        self.log("rl_loss", rl_loss)
        # Additional logging with wandb.
        import wandb
        wandb.log({
            "train/mean_reward": reward.mean().item(),
            "train/std_reward": reward.std().item(),
            "train/mean_latent": latent_state.mean().item(),
            "train/first_action": action[0].detach().cpu().numpy()
        }, commit=False)
        if self.current_epoch % 5 == 0 and idx==0:
            # Use the current batch (data) and its index (idx) as batch and batch_idx for plotting.
            self.plot_rl_reconstruction(x, x_recon, reward, data, idx, t, features, latent_state, action)
        return {"loss": rl_loss, "rl_loss": rl_loss}

    def validation_step(self, data, idx):
        """
        Validation step: similar to training step, but used for evaluation.
        
        This function:
        - Extracts features and samples a diffusion time step.
        - Computes the latent state, RL action, reward, and reconstruction.
        - Logs reward-related statistics.
        - Calls plot_rl_reconstruction to visualize the reconstruction quality.
        """
        device = next(self.parameters()).device
        x, _, features = self._extract_features(data)
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
        # Assume latent_rl_step is modified to return: (latent_state, action, reward, x_recon)
        latent_state, action, reward, x_recon = self.latent_rl_step(x, t, features)
        
        rl_loss = -torch.mean(reward)
        self.log("val_rl_loss", rl_loss)
        
        # Log additional statistics with wandb
        wandb.log({
            "val/mean_reward": reward.mean().item(),
            "val/std_reward": reward.std().item(),
            "val/mean_latent": latent_state.mean().item(),
            "val/first_action": action[0].detach().cpu().numpy()
        }, commit=False)
        

        
        return {"loss": rl_loss, "rl_loss": rl_loss}


    def forward(self, *args, **kwargs):
        # For prediction, we can use the parent's forecasting forward pass.
        return super().forward(*args, **kwargs)


    def evaluate_sample_quality(self, data):
        """
        Evaluate sample quality by comparing reconstruction error with predicted reward.
        """
        device = next(self.parameters()).device
        x, _, features = self._extract_features(data)
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
        
        # Get latent state, action, and reward
        latent_state, action, reward = self.latent_rl_step(x, t, features)
        
        # Decode the latent action into a reconstruction (assume self.decoder exists)
        reconstruction = self.decoder(action)  # or however you map latent actions to outputs
        
        # Compute reconstruction error (e.g., MSE between reconstruction and ground truth)
        mse_loss = torch.nn.functional.mse_loss(reconstruction, x, reduction="mean")
        
        # Log both metrics for analysis
        wandb.log({"predicted_reward": reward.mean().item(), "mse_loss": mse_loss.item()})
        
        # You could also return these values for further analysis
        return reward, mse_loss

    # During evaluation, you might sample multiple latent actions per input:
    def multi_sample_evaluation(self, data, num_samples=5):
        device = next(self.parameters()).device
        x, _, features = self._extract_features(data)
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
        latent_state, _, _ = self.latent_rl_step(x, t, features)
        
        rewards = []
        mse_losses = []
        for _ in range(num_samples):
            # Sample an action and get corresponding reward
            action = self.policy(latent_state)[0]  # Assuming the policy returns a tuple
            reward = self.latent_reward_model(latent_state)
            
            # Decode and compute reconstruction error
            reconstruction = self.decoder(action)
            mse_loss = torch.nn.functional.mse_loss(reconstruction, x, reduction="mean")
            
            rewards.append(reward.mean().item())
            mse_losses.append(mse_loss.item())
        
        # Determine best sample based on a criterion (e.g., highest reward or lowest MSE)
        best_idx = mse_losses.index(min(mse_losses))
        best_action = best_idx  # or you can store the corresponding latent action
        wandb.log({
            "best_reward": rewards[best_idx],
            "best_mse_loss": mse_losses[best_idx]
        })
        return best_action, rewards, mse_losses

    def plot_rl_reconstruction(self, x, x_recon, reward, batch, batch_idx, t, features=None, latent_state=None, action=None):
        """
        Plot and visualize the reconstruction results generated in the RL stage.
        
        This function creates a multi-panel figure that shows:
        1. Original full time series with past/future windows.
        2. The reconstructed signal.
        3. The frequency spectrum (via FFT) comparison of the original and reconstructed signals.
        4. A histogram of the reward distribution.
        5. A bar plot of the first sample’s latent action (if available).
        
        The figure is saved to disk and logged to wandb.
        
        Args:
            x (Tensor): Original input data, shape [B, T, input_dim].
            x_recon (Tensor): Reconstruction output from the decoder, shape [B, T, input_dim].
            reward (Tensor): Reward values for each sample, shape [B].
            batch (dict): The batch dictionary containing metadata (e.g., past/future indices).
            batch_idx (int): Batch index for file naming.
            t (Tensor): Diffusion time steps.
            features (Tensor, optional): Additional features.
            latent_state (Tensor, optional): Latent state used in RL (for further analysis).
            action (Tensor, optional): The latent action sampled by the RL actor.
        """
        self.eval()
        sample_idx = 0  # Choose a sample from the batch for visualization.
        with torch.no_grad():
            # ----------------------------
            # 1. Extract one sample from the batch
            # ----------------------------
            batch_sample = {}
            for key, value in batch.items():
                if torch.is_tensor(value):
                    batch_sample[key] = value[sample_idx].detach().cpu().numpy()
                elif isinstance(value, (list, tuple)):
                    try:
                        batch_sample[key] = value[sample_idx]
                    except Exception:
                        batch_sample[key] = value
                else:
                    batch_sample[key] = value
            
            # Get the item_id; if not provided, create one from the "start" key.
            item_id = batch_sample.get("item_id", f"item_{batch_sample.get('start', 'unknown')}")
            
            # Create a directory for this item_id under self.save_dir/visualizations/
            save_dir = Path(self.save_dir) / "visualizations" / str(item_id)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # ----------------------------
            # 2. Extract window indices and full series from the batch sample
            # ----------------------------
            past_idx_dict = batch_sample.get("past_indices")
            future_idx_dict = batch_sample.get("future_indices")
            if past_idx_dict is None or future_idx_dict is None:
                print("Index fields are missing!")
                return
            past_start, past_end = past_idx_dict["start"], past_idx_dict["end"]
            future_start, future_end = future_idx_dict["start"], future_idx_dict["end"]
            full_series = self.full_series_dict.get(item_id)
            if full_series is None:
                print(f"Warning: No full series found for item_id: {item_id}")
                return

            # ----------------------------
            # 3. Create the figure with subplots.
            # ----------------------------
            # Here we create a 3x2 grid:
            # Row 0: Original full time series (left) and Reconstruction (right)
            # Row 1: Frequency Spectrum (left) and Reward Distribution (right)
            # Row 2: Latent Action (left) and (right unused)
            fig, axs = plt.subplots(3, 2, figsize=(16, 18))
            
            # --- Subplot (0,0): Original full time series with windows ---
            time_axis = np.arange(len(full_series))
            axs[0, 0].plot(time_axis, full_series, color="gray", lw=2, label="Full Series")
            axs[0, 0].axvspan(past_start, past_end + 1, color="blue", alpha=0.3, label="Past Window")
            axs[0, 0].axvspan(future_start, future_end + 1, color="red", alpha=0.3, label="Future Window")
            axs[0, 0].set_title("Original Time Series")
            axs[0, 0].legend(fontsize="small")
            
            # --- Subplot (0,1): Reconstruction ---
            x_sample = x[sample_idx, :, 0].detach().cpu().numpy()  # original signal (for context)
            x_recon_sample = x_recon[sample_idx, :, 0].detach().cpu().numpy()  # reconstructed signal
            axs[0, 1].plot(np.arange(len(x_sample)), x_sample, color="lightgray", lw=2, label="Original (Background)")
            axs[0, 1].plot(np.arange(len(x_recon_sample)), x_recon_sample, color="darkorange", lw=2, label="Reconstruction")
            axs[0, 1].set_title("Reconstruction")
            axs[0, 1].legend(fontsize="small")
            
            # --- Subplot (1,0): Frequency Spectrum ---
            fft_orig = np.fft.fft(x_sample)
            fft_recon = np.fft.fft(x_recon_sample)
            fft_orig_shift = np.fft.fftshift(fft_orig)
            fft_recon_shift = np.fft.fftshift(fft_recon)
            axs[1, 0].plot(np.log1p(np.abs(fft_orig_shift)), color="dodgerblue", lw=2, label="Original")
            axs[1, 0].plot(np.log1p(np.abs(fft_recon_shift)), color="orangered", lw=2, label="Reconstruction")
            axs[1, 0].set_title("Frequency Spectrum")
            axs[1, 0].legend(fontsize="small")
            axs[1, 0].set_xlabel("Frequency Bin")
            axs[1, 0].set_ylabel("Log Magnitude")
            
            # --- Subplot (1,1): Reward Distribution ---
            reward_np = reward.detach().cpu().numpy()
            axs[1, 1].hist(reward_np, bins=20, color="mediumpurple", alpha=0.7)
            axs[1, 1].set_title("Reward Distribution")
            axs[1, 1].set_xlabel("Reward")
            axs[1, 1].set_ylabel("Frequency")
            
            # --- Subplot (2,0): Latent Action Visualization ---
            if action is not None:
                action_np = action[sample_idx].detach().cpu().numpy()
                # If action_np is 2D, select the first time step.
                if action_np.ndim > 1:
                    action_plot = action_np[0]
                else:
                    action_plot = action_np
                axs[2, 0].bar(np.arange(len(action_plot)), action_plot, color="seagreen")
                axs[2, 0].set_title("Latent Action (First Time Step)")
                axs[2, 0].set_xlabel("Dimension")
                axs[2, 0].set_ylabel("Value")
            else:
                axs[2, 0].text(0.5, 0.5, "No action provided", horizontalalignment="center", verticalalignment="center")
                axs[2, 0].set_title("Latent Action")
            
            # --- Subplot (2,1): (Unused) Clear or add extra info if desired.
            axs[2, 1].axis('off')
            
            fig.suptitle(f"RL Reconstruction Evaluation for item {item_id} at epoch {self.current_epoch}", fontsize=18)
            fig.tight_layout(rect=[0, 0.03, 1, 0.95])
            
            # Save and log the figure.
            plot_path = save_dir / f"rl_reconstruction_epoch_{self.current_epoch:04d}_batch_{batch_idx}.png"
            fig.savefig(str(plot_path))
            plt.close(fig)
            wandb.log({
                f"rl_reconstruction_{item_id}": wandb.Image(str(plot_path), caption=f"RL Reconstruction for {item_id} at epoch {self.current_epoch}")
            })
        self.train()

    def compute_complex_reward(self, x, x_recon, latent_state, action):
        """
        Compute a composite reward that combines multiple factors:
        - Reconstruction reward: higher if the reconstruction error is low.
        - Consistency reward: higher if the latent state changes smoothly over time.
        - Realism reward: higher if a discriminator (or similar) judges the reconstruction as realistic.
        - Diversity reward: higher if the latent actions are diverse.
        
        Args:
            x (Tensor): Original input, shape [B, T, input_dim].
            x_recon (Tensor): Reconstructed input, shape [B, T, input_dim].
            latent_state (Tensor): Latent state from the encoder, shape [B, T, latent_dim].
            action (Tensor): RL action applied, shape [B, T, latent_dim] (or [B, latent_dim] if per-sample).
            
        Returns:
            reward (Tensor): Composite reward per sample, shape [B].
        """
        # 1. Reconstruction term: lower MSE means higher reward.
        rec_error = F.mse_loss(x_recon, x, reduction="none").mean(dim=[1, 2])
        rec_reward = -rec_error  # lower error yields higher reward

        # 2. Consistency term: measure smoothness over time.
        # Compute differences between consecutive latent states.
        # Assume latent_state is of shape [B, T, latent_dim]
        if latent_state.size(1) > 1:
            diff = latent_state[:, 1:, :] - latent_state[:, :-1, :]
            consistency_term = -diff.abs().mean(dim=[1,2])  # penalize abrupt changes
        else:
            consistency_term = torch.zeros_like(rec_reward)

        # 3. Realism term: if a discriminator is available, use its output.
        if hasattr(self, "discriminator") and self.discriminator is not None:
            # The discriminator should output higher scores for realistic reconstructions.
            realism = self.discriminator(x_recon)  # assume shape [B, 1]
            realism = realism.squeeze(1)  # shape: [B]
        else:
            realism = torch.zeros_like(rec_reward)

        # 4. Diversity term: encourage diverse latent actions.
        # Here, we compute the per-sample standard deviation over time (if available).
        if action.dim() > 2:
            diversity = action.std(dim=1).mean(dim=1)
        else:
            diversity = torch.zeros_like(rec_reward)

        # Weight each component appropriately; these hyperparameters need tuning.
        w_rec = 1.0
        w_cons = 0.5
        w_real = 0.5
        w_div = 0.1

        # Composite reward: higher is better.
        reward = w_rec * rec_reward + w_cons * consistency_term + w_real * realism + w_div * diversity
        return reward
