


import torch
import torch.nn.functional as F
from src.arch.god_dynamight import god_dynamight
from src.utils.tools import lagged_sequence_values
from src.utils.tools import extract
import numpy as np
from src.utils.plot_utils import plot_autoregressive_latents


PREDICTION_INPUT_NAMES = [
    "past_target",
    "past_observed_values",
    "feat_static_cat",
    "feat_static_real",
    "past_time_feat",
    "future_time_feat",
    "stats",
]

class LatentGuidance(torch.nn.Module):

    def __init__(self,
                 model,
                 prediction_length:int,
                 scale:float       = 1.0,
                 num_samples:int   = 1,
                 guidance:str      = "quantile",
                 missing_scenario:str="none",
                 missing_values:int = 0):
        super().__init__()
        self.model              = model
        self.prediction_length  = prediction_length
        self.scale              = scale
        self.num_samples        = num_samples
        self.guidance           = guidance
        self.missing_scenario   = missing_scenario
        self.missing_values     = missing_values

    def quantile_loss(self, y_pred, y_targ):
        # identical to yours…
        bns, L, C = y_targ.shape
        batch_size = bns // self.num_samples
        q = (torch.arange(self.num_samples, device=y_targ.device)
             .repeat(batch_size).float() + 1) / (self.num_samples + 1)
        q = q[:,None,None]
        e = y_targ - y_pred
        return torch.max(q * e, (q-1)*e)

    def energy_func(self, z, t, obs, obs_mask, feats):
        # compute a scalar energy on just the observed positions
        z_hat = self.model.fast_denoise(z, t, feats)
        if self.guidance=="MSE":
            per = F.mse_loss(z_hat, obs, reduction="none")
        else:  # quantile
            per = self.quantile_loss(z_hat, obs)
        return per[obs_mask.bool()].sum()

    def score_func(self, z, t, obs, obs_mask, feats):
        # ∇_z [–energy] at current z
        z = z.clone().requires_grad_(True)
        E = self.energy_func(z, t, obs, obs_mask, feats)
        return -torch.autograd.grad(E, z)[0]

    def scale_func(self, z, t, base_scale):
        # simple annealing schedule: later timesteps use smaller scale
        return base_scale * (t / self.model.timesteps)

    def guide(self, obs, obs_mask, feats, base_scale):
        """
        Run a *latent* reverse‐diffusion chain, injecting a small
        gradient step of –∇E at each iteration.
        """
        B, L, C = obs.shape
        device  = obs.device
        # initialize with pure noise
        z = torch.randn_like(obs, device=device)

        for i in reversed(range(self.model.timesteps)):
            ti = torch.full((B,), i, dtype=torch.long, device=device)
            # one p_sample step
            z = self.model.p_sample(z, ti, i, feats)

            # compute score and take a tiny step
            s = self.score_func(z, ti, obs, obs_mask, feats)
            α = self.scale_func(z, i, base_scale)
            z = z + α * s

        return z


class EvalNoGuidance(torch.nn.Module):
    _missing_scenarios = ["none", "RM", "BM-B", "BM-E"]

    def __init__(
        self,
        model: god_dynamight,
        prediction_length: int,
        scale: float = 1.0,
        num_samples: int = 1,
        guidance: str = "quantile",
        missing_scenario: str = "none",
        missing_values: int = 0,
    ):
        super().__init__()
        assert missing_scenario in self._missing_scenarios

        self.model = model
        self.prediction_length = prediction_length
        self.scale = scale
        self.num_samples = num_samples
        self.guidance = guidance
        self.missing_scenario = missing_scenario
        self.missing_values = missing_values



    def scale_func(self, y, t, base_scale):
        raise NotImplementedError("Must be implemented by a subclass!")

    def guide(self, observation, observation_mask, features, scale):
        raise NotImplementedError("Must be implemented by a subclass!")

    def forward(
        self,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        feat_static_cat: torch.Tensor = None,
        feat_static_real: torch.Tensor = None,
        past_time_feat: torch.Tensor = None,
        future_time_feat: torch.Tensor = None,
        stats: torch.Tensor = None,
    ):
        device = next(self.model.parameters()).device
        future_target = torch.zeros(
            past_target.shape[0], self.prediction_length, device=device
        )
        # Prepare input data
        # print('past_target:', past_target.shape)
        # print('past_observed_values:', past_observed_values.shape)
        # print('feat_static_cat:', feat_static_cat.shape)
        # print('feat_static_real:', feat_static_real.shape)
        # print('future_target:', future_target.shape)
        data = dict(
            feat_static_cat=feat_static_cat.to(device) if feat_static_cat is not None else None,
            feat_static_real=feat_static_real.to(device) if feat_static_real is not None else None,
            past_time_feat=past_time_feat.to(device) if past_time_feat is not None else None,
            past_target=past_target.to(device),
            future_target=future_target,
            past_observed_values=past_observed_values.to(device) if past_observed_values is not None else None,
            future_time_feat=future_time_feat.to(device) if future_time_feat is not None else None,
            stats=stats.to(device) if stats is not None else None,
        )
        #  Extract features from the past target
        observation, scale_params, features = self.model._extract_features(data)
        observation = observation.to(device)
        t = torch.zeros(observation.shape[0], device=device, dtype=torch.long)

        #  Encode and Decode for Forecasting
        z, pi, mu, log_var, comp_idx  = self.model.encoder(observation,t, features)  # Encode
        reconstructed = self.model.decoder(z, features)*scale_params  # Decode
        # print('reconstructed:', reconstructed.shape)
        
        #  Forecast the future steps
        pred = reconstructed[:, -self.prediction_length:, ]  # Extract only future steps
        #print('pred:', pred.shape)
        return pred.detach().cpu()

    def get_predictor(self, input_transform, batch_size=40, device=None):
        from src.exp.predictor import PyTorchPredictorWGrads
        print('prediction_length:', self.prediction_length)
        return PyTorchPredictorWGrads(
            prediction_length=self.prediction_length,
            input_names=PREDICTION_INPUT_NAMES,
            prediction_net=self,
            batch_size=batch_size,
            input_transform=input_transform,
            device=device,
        )





class latentGuidance(torch.nn.Module):
    _missing_scenarios = ["none", "RM", "BM-B", "BM-E"]

    def __init__(
        self,
        model: god_dynamight,
        prediction_length: int,
        scale: float = 1.0,
        num_samples: int = 1,
        guidance: str = "quantile",
        missing_scenario: str = "none",
        missing_values: int = 0,
    ):
        super().__init__()
        assert missing_scenario in self._missing_scenarios

        self.model = model
        self.prediction_length = prediction_length
        self.scale = scale
        self.num_samples = num_samples
        self.guidance = guidance
        self.missing_scenario = missing_scenario
        self.missing_values = missing_values

    def quantile_loss(self, y_prediction, y_target):
        assert y_target.shape == y_prediction.shape
        device = y_prediction.device
        batch_size_x_num_samples, length, ch = y_target.shape
        batch_size = batch_size_x_num_samples // self.num_samples
        # num_samples uniformly distributed quantiles between 0 and 1
        # repeat for each element in the batch
        q = (torch.arange(self.num_samples).repeat(batch_size) + 1).to(
            device
        ) / (self.num_samples + 1)
        # (batch_size x num_samples,)

        q = q[:, None, None]  # (batch_size x num_samples, 1, 1)
        e = y_target - y_prediction
        loss = torch.max(q * e, (q - 1) * e)
        return loss

    def energy_func(self, z, t, observation, observation_mask, features):
        if self.guidance == "MSE":
            #print('y:', y.shape)
            #z = self.model.encoder(y, t, features)
            z_denoised = self.model.fast_denoise(z, t, features)
            #print('y_reconstructed:', y_reconstructed.shape)
            return F.mse_loss(
                z_denoised,
                observation,
                reduction="none",
            )[observation_mask == 1].sum()
        elif self.guidance == "quantile":
            #z = self.model.encoder(y, t, features)
            z_denoised = self.model.fast_denoise(z, t, features)
            #print('y_reconstructed:', y_reconstructed.shape)
            #y_reconstructed = self.fast_denoise_wrapper(z_denoised, t, features)
            return self.quantile_loss(
                z_denoised,
                observation,
            )[observation_mask == 1].sum()
        else:
            raise ValueError(f"Unknown guidance {self.guidance}!")

    def score_func(self, y, t, observation, observation_mask, features):
        with torch.enable_grad():
            y.requires_grad_(True)
            Ey = self.energy_func(
                y, t, observation, observation_mask, features
            )
            return -torch.autograd.grad(Ey, y)[0]

    def scale_func(self, y, t, base_scale):
        raise NotImplementedError("Must be implemented by a subclass!")

    def guide(self, observation, observation_mask, features, scale):
        raise NotImplementedError("Must be implemented by a subclass!")


    def forward(
        self,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        feat_static_cat: torch.Tensor = None,
        feat_static_real: torch.Tensor = None,
        past_time_feat: torch.Tensor = None,
        future_time_feat: torch.Tensor = None,
        stats: torch.Tensor = None,
    ):
        device = next(self.model.parameters()).device

        future_target = torch.zeros(
            past_target.shape[0], self.prediction_length, device=device
        )
        data = dict(
            feat_static_cat=feat_static_cat.to(device)
            if feat_static_cat is not None
            else None,
            feat_static_real=feat_static_real.to(device)
            if feat_static_real is not None
            else None,
            past_time_feat=past_time_feat.to(device)
            if past_time_feat is not None
            else None,
            past_target=past_target.to(device),
            future_target=future_target,
            past_observed_values=past_observed_values.to(device)
            if past_observed_values is not None
            else None,
            future_time_feat=future_time_feat.to(device)
            if future_time_feat is not None
            else None,
            stats=stats.to(device) if stats is not None else None,
        )

        observation, scale_params, features = self.model._extract_features(data)
        observation = observation.to(device)
        
        batch_size, length, ch = observation.shape
        prior_mask = past_observed_values[:, : -self.model.context_length]
        context_mask = past_observed_values[:, -self.model.context_length :]
        future_mask = torch.zeros_like(future_target)
        observation_mask = torch.cat([context_mask, future_mask], dim=1)
        if self.model.use_lags:
            lagged_mask = lagged_sequence_values(
                self.model.lags_seq,
                prior_mask,
                observation_mask,
                dim=1,
            )
            observation_mask = torch.cat(
                [observation_mask[:, :, None], lagged_mask], dim=-1
            )
        else:
            observation_mask = observation_mask[:, :, None]
        
        # Repeat the observation and mask for multiple samples.
        observation = observation.repeat_interleave(self.num_samples, dim=0)
        observation_mask = observation_mask.repeat_interleave(self.num_samples, dim=0)
        if features is not None:
            orig_features = features
            features = features.repeat_interleave(self.num_samples, dim=0)
        else:
            orig_features = None

        base_scale = self.scale

        # ---- Stage 1: Guidance ----
        # Call the guide function to compute the noisy latent
        pred = self.guide(observation, observation_mask, features, base_scale)
        # Save the output immediately after guidance (for diagnostic visualization)
        # (Assuming pred shape is [B*num_samples, T, C])
        pred_after_guide = pred.clone()

        # ---- Stage 2: Reshape and Average ----
        pred = pred.reshape(batch_size, self.num_samples, length, ch)
        pred_avg = pred.mean(dim=1)  # shape: [B, T, C]

        # ---- Stage 3: Decoding ----
        pred_decoded = self.model.decoder(pred_avg, orig_features)  # decode the latent

        # ---- Diagnostics: Save Plots ----
        save_dir = Path(self.model.save_dir) / "test_results"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot 1: Output after Guide (before reshape/average)
        # We'll plot the first sample from the repeated batch. Assume first sample and channel 0.
        guided_plot = pred_after_guide[0, :, 0].detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(guided_plot, color='purple', linewidth=2)
        ax.plot(pred_avg[0, :, 0].detach().cpu().numpy(), color='orange', linewidth=2)
        ax.set_title("After Guide (Before Reshape/Average)", fontsize=18)
        for spine in ax.spines.values():
            spine.set_visible(False)
        guided_filename = save_dir / "pred_after_guide.png"
        plt.savefig(str(guided_filename), bbox_inches="tight")
        plt.close(fig)
        
        # Plot 2: Decoded Output (Full)
        decoded_plot = pred_decoded[0, :, 0].detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(decoded_plot, color='darkgreen', linewidth=2)
        ax.set_title("Decoded Output (Full)", fontsize=18)
        for spine in ax.spines.values():
            spine.set_visible(False)
        decoded_filename = save_dir / "pred_after_decoder.png"
        plt.savefig(str(decoded_filename), bbox_inches="tight")
        plt.close(fig)
        
        # Plot 3: Final Prediction (Last prediction_length time steps)
        final_pred = pred_decoded[:, -self.prediction_length:, :].detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 4))
        # Plot the first sample and first channel
        ax.plot(final_pred[0, :, 0], color='darkblue', linewidth=2)
        ax.set_title("Final Prediction (Forecast Region)", fontsize=18)
        for spine in ax.spines.values():
            spine.set_visible(False)
        final_filename = save_dir / "final_prediction.png"
        plt.savefig(str(final_filename), bbox_inches="tight")
        plt.close(fig)
        
        # ---- Return Final Prediction ----
        return pred_decoded[:, -self.prediction_length:, :]

    def get_predictor(self, input_transform, batch_size=40, device=None):
        from src.exp.predictor import PyTorchPredictorWGrads
        return PyTorchPredictorWGrads(
            prediction_length=self.prediction_length,
            input_names=PREDICTION_INPUT_NAMES,
            prediction_net=self,
            batch_size=batch_size,
            input_transform=input_transform,
            device=device,
        )

    def fast_denoise_wrapper(self,z_denoised,t,features):
        #print('z_denoised:', z_denoised.shape)
        if z_denoised.shape[0] > 100:
            batch_size = 2  # Adjust based on memory constraints
            y_reconstructed = []

            for i in range(0, z_denoised.shape[0], batch_size):
                z_batch = z_denoised[i:i + batch_size]
                features_batch = features[i:i + batch_size] if features is not None else None
                y_reconstructed_batch = self.model.decoder(z_batch, features_batch)
                y_reconstructed.append(y_reconstructed_batch)

            y_reconstructed = torch.cat(y_reconstructed, dim=0)
        else:
            y_reconstructed = self.model.decoder(z_denoised, features) 
        return y_reconstructed


class latentDDPMAutoReGuidance(latentGuidance):
    def __init__(
        self,
        model: god_dynamight,
        prediction_length: int,
        scale: float = 1,
        num_samples: int = 1,
        guidance: str = "quantile",
        missing_scenario: str = "none",
        missing_values: int = 0,
    ):
        super().__init__(
            model,
            prediction_length,
            scale,
            num_samples,
            guidance,
            missing_scenario,
            missing_values,
        )

    def scale_func(self, y, t, base_scale):
        # Scale factor from the model's posterior variance.
        return extract(self.model.posterior_variance, t, y.shape) * base_scale

    @torch.no_grad()
    def _reverse_diffusion_autoregressive(self, observation, observation_mask, features, base_scale):
        """
        Perform reverse diffusion in an autoregressive manner, where the prediction length
        is the autoregressive part, and the state length is context length + slice length.
        The final slice will cover the last timestamp of the prediction length.
        """
        device = observation.device
        batch_size = observation.shape[0]
        T = self.model.timesteps
        context_length = self.model.context_length
        prediction_length = self.model.prediction_length
        total_length = context_length + prediction_length
        # Compute state slice length (L) based on the prediction length.
        L_float = (total_length) / (T-1)  # Adjusted to make the prediction length autoregressive
        L = int(round(L_float))
        
        
        # Compute initial latent from the observation (at t=0).
        t0 = torch.zeros(batch_size, device=device, dtype=torch.long)
        if self.model.mode == 'Gaussian':
            z_start, _, _ = self.model.encoder(observation, t=t0, features=features)
        else:
            z_start, _, _, _, _ = self.model.encoder(observation, t=t0, features=features)
        
        # Initialize final latent container (this should have a size of context_length + prediction_length).
        final_latent = torch.zeros(z_start.shape[0], context_length + prediction_length, z_start.shape[2], device=device)
        seq = torch.randn_like(observation)

        # Loop over each segment (for autoregressive prediction).
        seqs=[]
        for seg in reversed(range(0, self.model.timesteps)):
            # Compute indices for the current segment.
            t_cur = torch.full((batch_size,), seg, device=device, dtype=torch.long)
            if self.model.mode == 'Gaussian':
                z_observed, _, _ = self.model.encoder(observation, t=t_cur, features=features)
            else:
                z_observed, pi, mu, log_var, comp_idx = self.model.encoder(observation, t=t_cur, features=features)
            mask, future_mask = self.model.mask_by_t(z_observed, seg)
            # Denoise using the model's p_sample (or a similar function).
            # This call provides the denoised segment for the current step.
            seq = self.model.p_sample_autoregressive(seq, t_cur, seg, features)
            
            # Compute scale from the posterior variance.
            scale = self.scale_func(seq, t_cur, base_scale=base_scale)
            
            # Apply the score function for guidance.
            seq = seq + scale * self.score_func(
                seq,
                t_cur,
                observation=z_observed,
                observation_mask=observation_mask,
                features=features,
            )
            seqs.append(seq)
            # # Overwrite the corresponding region in final_latent.
        fig = plot_autoregressive_latents(z_start, seqs, seq, sample_idx=0, save_dir=self.model.save_dir)

        return seq

    def guide(self, observation, observation_mask, features, base_scale):
        # Use the autoregressive reverse diffusion to produce the final latent.
        final_latent = self._reverse_diffusion_autoregressive(
            observation, observation_mask, features, base_scale
        )
        # Decode the final stitched latent to produce the guided output.
        #guided_output = self.model.decoder(final_latent, features)
        return final_latent

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
class latentDDPMGuidance(latentGuidance):
    def __init__(
        self,
        model: god_dynamight,
        prediction_length: int,
        scale: float = 1,
        num_samples: int = 1,
        guidance: str = "quantile",
        missing_scenario: str = "none",
        missing_values: int = 0,
    ):
        super().__init__(
            model,
            prediction_length,
            scale,
            num_samples,
            guidance,
            missing_scenario,
            missing_values,
        )

    def scale_func(self, y, t, base_scale):
        return extract(self.model.posterior_variance, t, y.shape) * base_scale

    @torch.no_grad()
    def _reverse_diffusion(
        self, observation, observation_mask, features, base_scale
    ):
        device = observation.device
        batch_size = observation.shape[0]
        #print('observation batch_size:', batch_size)
        seq = torch.randn_like(observation)
        #print('batch_size 1:', batch_size)
        t = torch.full((batch_size,), 0, device=device, dtype=torch.long)
        z_observed, pi, mu, log_var, comp_idx  = self.model.encoder(observation,t, features) 


        #self.model.save_dir.mkdir(parents=True, exist_ok=True)

        for i in reversed(range(0, self.model.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            #print('t:', t.shape)
            seq = self.model.p_sample(seq, t, i, features)
            #print('seq:', seq.shape)
            #print('seq 2:', seq.shape)
            scale = self.scale_func(seq, t, base_scale=base_scale)
            #print('scale 3:', scale.shape)
            seq = seq + scale * self.score_func(
                seq,
                t,
                observation=z_observed,
                observation_mask=observation_mask,
                features=features,
            )
            # Adjust indexing as needed if your tensor has more dimensions.
            # seq_plot = seq[0, :, 0].detach().cpu().numpy()
            # fig, ax = plt.subplots(figsize=(10, 4))
            # time_axis = np.arange(seq_plot.shape[0])
            # ax.plot(time_axis, seq_plot, color='royalblue', linewidth=2)
            # ax.set_title(f"Guidance Step {i}", fontsize=16)
            # Remove spines for a cleaner look.
            # Save the figure to the save_dir.
            #filename = self.model.save_dir / f"guidance_step_{i:04d}.png"
            #lt.savefig(str(filename), bbox_inches="tight")
            #plt.close(fig)

        return seq

    def guide(self, observation, observation_mask, features, base_scale):
        return self._reverse_diffusion(
            observation, observation_mask, features, base_scale
        )





class latentDDIMGuidance(latentGuidance):
    _skip_types = ["uniform", "quadratic"]

    def __init__(
        self,
        model: god_dynamight,
        prediction_length: int,
        eta: float = 0.0,
        skip_factor: int = 1,
        skip_type: str = "uniform",
        scale: float = 1,
        num_samples: int = 1,
        guidance: str = "quantile",
        missing_scenario: str = "none",
        missing_values: int = 0,
    ):
        super().__init__(
            model,
            prediction_length,
            scale,
            num_samples,
            guidance,
            missing_scenario,
            missing_values,
        )
        assert skip_type in self._skip_types
        self.eta = eta
        self.skip_factor = skip_factor
        self.skip_type = skip_type

    def scale_func(self, y, t, base_scale):
        return (
            extract(self.model.sqrt_one_minus_alphas_cumprod, t, y.shape)
            * base_scale
        )

    def _get_timesteps(self):
        if self.skip_type == "uniform":
            timesteps = range(0, self.model.timesteps, self.skip_factor)
        elif self.skip_type == "quadratic":
            n_test_timesteps = int(self.model.timesteps / self.skip_factor)
            c = 1 - self.skip_factor / self.model.timesteps
            timesteps = np.square(
                np.linspace(
                    0, np.sqrt(self.model.timesteps * c), n_test_timesteps
                )
            )
            timesteps = timesteps.astype(np.int64).tolist()
        timesteps = sorted(set(timesteps))
        return timesteps

    @torch.no_grad()
    def _reverse_ddim(
        self, observation, observation_mask, features, base_scale
    ):
        device = observation.device
        batch_size = observation.shape[0]
        timesteps = self._get_timesteps()
        timesteps_prev = [-1] + timesteps[:-1]

        seq = torch.randn_like(observation)
        # print('time steps:', timesteps)
        # print('time steps prev:', timesteps_prev)
        for i, j in zip(reversed(timesteps), reversed(timesteps_prev)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            t_prev = torch.full(
                (batch_size,), j, device=device, dtype=torch.long
            )
            noise = self.model.denoiser(seq, t, features)
            scale = self.scale_func(seq, t, base_scale=base_scale)
            noise = noise - scale * self.score_func(
                seq,
                t,
                observation=observation,
                observation_mask=observation_mask,
                features=features,
            )
            seq = self.model.p_sample_genddim(
                seq,
                t,
                t_index=i,
                t_prev=t_prev,
                eta=self.eta,
                features=features,
                noise=noise,
            )
            seq = self.model.decoder(seq, features)
        return seq

    def guide(self, observation, observation_mask, features, base_scale):
        return self._reverse_ddim(
            observation, observation_mask, features, base_scale
        )