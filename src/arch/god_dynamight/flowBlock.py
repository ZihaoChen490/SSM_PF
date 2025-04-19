import torch.nn as nn
import torch.nn as nn
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform
from nflows.transforms import CompositeTransform
from .LatentConsistentModel import god_dynamight
class ConditionalFlow(nn.Module):
    def __init__(self, latent_dim, num_flows=5, hidden_features=64):
        """
        Constructs a conditional flow that works on inputs of shape [B, L, latent_dim].
        The flow is applied in a time-distributed fashion by flattening the sequence dimension.
        """
        super().__init__()
        # Create a list of autoregressive transforms
        self.transforms = nn.ModuleList([
            MaskedAffineAutoregressiveTransform(
                features=latent_dim,
                hidden_features=hidden_features
            ) for _ in range(num_flows)
        ])
        # Create a composite transform from the list
        self.transform = CompositeTransform(self.transforms)
    
    def forward(self, z0, condition=None):
        """
        Args:
            z0: latent tensor of shape [B, L, C] (C = latent_dim)
            condition: optional conditioning variable. If provided as [B, condition_dim],
                       it will be repeated along L to shape [B, L, condition_dim].
        Returns:
            z: transformed latent tensor, shape [B, L, C]
            log_det_jacobian: log-determinant for each sample, shape [B]
        """
        B, L, C = z0.shape
        
        # Flatten the time dimension: [B, L, C] -> [B*L, C]
        z0_flat = z0.view(B * L, C)
        
        # If condition is provided and is per-sample (shape [B, cond_dim]),
        # repeat it for each time step.
        if condition is not None:
            # Expand condition to [B, 1, cond_dim] then repeat along the sequence dimension.
            # Finally, flatten into [B*L, cond_dim].
            if condition.dim() == 2:  # shape [B, cond_dim]
                condition = condition.unsqueeze(1).expand(B, L, -1).contiguous().view(B * L, -1)
            # Otherwise, if condition is already time-dependent (shape [B, L, cond_dim]),
            # you can flatten it similarly.
            elif condition.dim() == 3:
                condition = condition.view(B * L, -1)
        
        # Apply the flow (which expects 2D input)
        z_flat, log_det = self.transform(z0_flat, context=condition)
        
        # Reshape the output back to [B, L, C]
        z = z_flat.view(B, L, C)
        # The log determinant was computed per transformed element (flattened),
        # so we reshape it to [B, L] and then sum over the sequence dimension to get [B]
        log_det = log_det.view(B, L).sum(dim=1)
        
        return z, log_det





class consistency_god_dynamight(god_dynamight):
    def __init__(
        self,
        backbone_parameters,
        timesteps,
        diffusion_scheduler,
        context_length,
        prediction_length,
        num_feat_dynamic_real: int = 0,
        num_feat_static_cat: int = 0,
        num_feat_static_real: int = 0,
        cardinalities=None,
        freq=None,
        normalization="none",
        use_features=False,
        use_lags=True,
        lr=1e-3,
        init_skip=True,
        noise_observed=True,
    ):
        super().__init__(
            backbone_parameters,
            timesteps=timesteps,
            diffusion_scheduler=diffusion_scheduler,
            context_length=context_length,
            prediction_length=prediction_length,
            num_feat_dynamic_real=num_feat_dynamic_real,
            num_feat_static_cat=num_feat_static_cat,
            num_feat_static_real=num_feat_static_real,
            cardinalities=cardinalities,
            freq=freq,
            normalization=normalization,
            use_features=use_features,
            use_lags=use_lags,
            lr=lr,
            pretrain_mode=False,
        )
        self.distillation=True

#     def consistent_denoise(self, model, x_t, sigmas, **model_kwargs):
#         import torch.distributed as dist

#         if not self.distillation:
#             c_skip, c_out, c_in = [
#                 append_dims(x, x_t.ndim) for x in self.get_scalings(sigmas)
#             ]
#         else:
#             c_skip, c_out, c_in = [
#                 append_dims(x, x_t.ndim)
#                 for x in self.get_scalings_for_boundary_condition(sigmas)
#             ]
#         rescaled_t = 1000 * 0.25 * torch.log(sigmas + 1e-44)
#         # print('c_in', c_in)
#         # print('c_out', c_out)
#         # print('x_t', x_t)
#         # print('rescaled_t', rescaled_t)
#         predicted_noise = model(c_in * x_t, rescaled_t, **model_kwargs)
#         #print('predicted_noise', predicted_noise)
#         denoised = c_out * predicted_noise + c_skip * x_t
#         return predicted_noise, denoised
#     def get_snr(self, sigmas):
#         return sigmas**-2
#     def consistency_loss(
#         self,
#         z_start,
#         num_scales,
#         model_kwargs=None,
#         target_model=None,
#         teacher_model=None,
#         teacher_diffusion=None,
#         noise=None,
#     ):
#         if model_kwargs is None:
#             model_kwargs = {}
#         if noise is None:
#             noise = torch.randn_like(z_start)
#         #print('z_start',z_start)
#         dims = z_start.ndim

#         print("=== Inspecting z_start ===")
#         print(f"z_start device: {z_start.device}")
#         print(f"z_start shape: {z_start.shape}")
#         print(f"z_start contains NaNs: {torch.isnan(z_start).sum().item()}")
#         print(f"z_start contains Infs: {torch.isinf(z_start).sum().item()}")
#         print(f"z_start min: {torch.min(z_start)}")
#         print(f"z_start max: {torch.max(z_start)}")
#         assert torch.isfinite(z_start).all(), "z_start contains non-finite values!"

#         if target_model:

#             @torch.no_grad()
#             def target_denoise_fn(z, t):
#                 return self.consistent_denoise(target_model,z, t, **model_kwargs)[1]

#         else:
#             raise NotImplementedError("Must have a target model")

#         if teacher_model:

#             @torch.no_grad()
#             def teacher_denoise_fn(x, t):
#                 return teacher_diffusion.denoiser(x, t, **model_kwargs)

#         @torch.no_grad()
#         def heun_solver(samples, t, next_t, z0):
#             z = samples
#             if teacher_model is None:
#                 denoise = z0
#             else:
#                 denoise = teacher_denoise_fn(z, t)
#             d = (z - denoise) / append_dims(t, dims)
#             samples = z + d * append_dims(next_t - t, dims)
#             if teacher_model is None:
#                 denoise = z0
#             else:
#                 denoise = teacher_denoise_fn(samples, next_t)

#             next_d = (samples - denoise) / append_dims(next_t, dims)
#             samples = z + (d + next_d) * append_dims((next_t - t) / 2, dims)
#             return samples

#         @torch.no_grad()
#         def euler_solver(samples, t, next_t, z0):
#             z = samples
#             if teacher_model is None:
#                 denoise = z0
#             else:
#                 denoise = teacher_denoise_fn(z, t)
#             d = (z - denoise) / append_dims(t, dims)
#             samples = z + d * append_dims(next_t - t, dims)
#             return samples

#         indices = torch.randint(
#             0, num_scales - 1, (z_start.shape[0],), device=z_start.device
#         )
#         # sigmas_full = get_sigmas_karras(num_scales + 1, self.sigma_min, self.sigma_max, self.rho, z_start.device)
#         # sigmas = sigmas_full[:-1]
#         # #print('sigmas', sigmas)
#         t = self.sigma_max ** (1 / self.rho) + indices / (num_scales - 1) * (
#             self.sigma_min ** (1 / self.rho) - self.sigma_max ** (1 / self.rho)
#         )
#         t = t**self.rho

#         t2 = self.sigma_max ** (1 / self.rho) + (indices + 1) / (num_scales - 1) * (
#             self.sigma_min ** (1 / self.rho) - self.sigma_max ** (1 / self.rho)
#         )
#         t2 = t2**self.rho
#         #print('t2',t2)
#         #print('z_start', z_start)
#         #print('noise', noise)
#         z_t = z_start + noise * append_dims(t, dims)
#         assert torch.isfinite(z_t).all(), "z_t contains non-finite values!"
#         #print('z_t', z_t)
#         dropout_state = torch.get_rng_state()
#         #print('droupout_state', dropout_state)
#         distiller = self.consistent_denoise(self.cm, z_t, t, **model_kwargs)[1]
#         assert torch.isfinite(distiller).all(), "distiller contains non-finite values!"

#         # print('z_t', z_t)
#         if teacher_model is None:
#             z_t2 = euler_solver(z_t, t, t2, z_start).detach()
#         else:
#             z_t2 = heun_solver(z_t, t, t2, z_start).detach()
#         #print('z_t2', z_t2)
#         #print('t2', t2)

#         torch.set_rng_state(dropout_state)
#         distiller_target = target_denoise_fn(z_t2, t2)
#         distiller_target = distiller_target.detach()
#         assert torch.isfinite(distiller_target).all(), "distiller_target contains non-finite values!"

#         #print('num_scales', num_scales)
#         #print('karas_sigma', self.sigma_min, self.sigma_max, self.rho)
#         #print('karas_sigma', sigmas)
#         snrs = self.get_snr(t)
#         #print('snrs', snrs)
#         weights = get_weightings(self.weight_schedule, snrs, self.sigma_data)
#         print('weights', weights)
#         print('distiller', distiller)
#         print('distiller_target',distiller_target)
#         if self.loss_norm == "l1":
#             diffs = torch.abs(distiller - distiller_target)
#             loss = mean_flat(diffs) * weights
#         elif self.loss_norm == "l2":
#             diffs = (distiller - distiller_target) ** 2
#             loss = mean_flat(diffs) * weights
#         elif self.loss_norm == "l2-32":
#             distiller = F.interpolate(distiller, size=32, mode="bilinear")
#             distiller_target = F.interpolate(
#                 distiller_target,
#                 size=32,
#                 mode="bilinear",
#             )
#             diffs = (distiller - distiller_target) ** 2
#             loss = mean_flat(diffs) * weights
#         elif self.loss_norm == "lpips":
#             if z_start.shape[-1] < 256:
#                 distiller = F.interpolate(distiller, size=224, mode="bilinear")
#                 distiller_target = F.interpolate(
#                     distiller_target, size=224, mode="bilinear"
#                 )

#             loss = (
#                 self.lpips_loss(
#                     (distiller + 1) / 2.0,
#                     (distiller_target + 1) / 2.0,
#                 )
#                 * weights
#             )
#         else:
#             raise ValueError(f"Unknown loss norm {self.loss_norm}")
#         print('loss',loss)
#         cm_loss = (loss*weights).mean()
#         print('cm_loss',cm_loss)
#         return cm_loss



        
#     def get_scalings(self, sigma):
#         c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
#         c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2) ** 0.5
#         c_in = 1 / (sigma**2 + self.sigma_data**2) ** 0.5
#         return c_skip, c_out, c_in

#     def get_scalings_for_boundary_condition(self, sigma):
#         c_skip = self.sigma_data**2 / (
#             (sigma - self.sigma_min) ** 2 + self.sigma_data**2
#         )
#         c_out = (
#             (sigma - self.sigma_min)
#             * self.sigma_data
#             / (sigma**2 + self.sigma_data**2) ** 0.5
#         )
#         c_in = 1 / (sigma**2 + self.sigma_data**2) ** 0.5
#         return c_skip, c_out, c_in


#     def training_step(self, data, idx):
#         assert self.training is True
#         device = next(self.encoder.parameters()).device
#         if self.pretrain_mode:
#             # 1) Extract x from data
#             pretrain_loss = self.autoencoder_training_step(data,idx)
#             self.log("pretrain_loss", pretrain_loss)
#             return pretrain_loss
#         # elif self.consistency_mode:
#         #     x, _, features = self._extract_features(data)
#         #     #print('x is',x)
#         #     t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
#         #     z_start, mu, log_var = self.encoder(x, t, features)
#         #     #print('z_start_encoder',z_start)
#         #     assert torch.isfinite(z_start).all(), "z_start_before contains non-finite values!"
#         #     consistency_loss = self.consistency_loss(
#         #         z_start,  self.timesteps,  model_kwargs={"features": features},
#         #         target_model=self.denoiser)
#         #     consistency_loss = consistency_loss.mean()
#         #     print('cm_loss', consistency_loss)
#         #     self.log("cm_loss", consistency_loss)
#         #     return consistency_loss
#         else:
#             x, _, features = self._extract_features(data)
#             t = torch.randint(
#                 0, self.timesteps, (x.shape[0],), device=device
#             ).long()
            
#             elbo_loss, xt, noise = self.p_losses(x, t, features, loss_type="l2")
#             self.log("diffusion_loss", elbo_loss)
#             return  {"loss": elbo_loss,
#                 "elbo_loss": elbo_loss,}
