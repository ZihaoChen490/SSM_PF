# from Blade_diffusion

import torch
import torch.nn as nn
import torch.nn.functional as F
#import RNN

class Blade_NoiseScheduler(nn.Module):
    # Here k is the kersize, k=num_tokens-1
    def __init__(self,
                 num_timesteps=600,
                 beta_start=0.8,
                 beta_end=0.002,
                 beta_schedule="linear"):
        super().__init__()

        self.num_timesteps = num_timesteps
        if beta_schedule == "linear":
            self.betas = torch.linspace(
                beta_start, beta_end, num_timesteps, dtype=torch.float32)
        elif beta_schedule == "quadratic":
            self.betas = torch.linspace(
                beta_start ** 0.5, beta_end ** 0.5, num_timesteps, dtype=torch.float32) ** 2
        elif beta_schedule == "random":
            self.betas = torch.rand(num_timesteps) * (beta_end - beta_start) + beta_start
        self.alphas = 1.0 - self.betas
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(
            self.alphas_cumprod[:-1], (1, 0), value=1.)
        # required for self.add_noise
        sqrt_alphas_cumprod = self.alphas_cumprod ** 0.5
        sqrt_one_minus_alphas_cumprod = (1 - self.alphas_cumprod) ** 0.5
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod)
        # required for reconstruct_x0
        sqrt_inv_alphas_cumprod = torch.sqrt(1 / self.alphas_cumprod)
        self.register_buffer("sqrt_inv_alphas_cumprod", sqrt_inv_alphas_cumprod)
        sqrt_inv_alphas_cumprod_minus_one = torch.sqrt(
            1 / self.alphas_cumprod - 1)
        self.register_buffer("sqrt_inv_alphas_cumprod_minus_one", sqrt_inv_alphas_cumprod_minus_one)

        # required for q_posterior
        posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1. - self.alphas_cumprod)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)
        posterior_variance = (
            self.betas
            * (1.0 - self.alphas_cumprod_prev)
            / (1.0 - self.alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)

        #print('self.betas', self.betas)

        # print('self.alphas_cumprod_prev', self.alphas_cumprod_prev)
        # print('s1 sqrt_alphas_cumprod', sqrt_alphas_cumprod)
        # print('s2 sqrt_one_minus_alphas_cumprod', sqrt_one_minus_alphas_cumprod)
        # print('sqrt_inv_alphas_cumprod', sqrt_inv_alphas_cumprod)
        # print('posterior_mean_coef1', posterior_mean_coef1)
        # print('posterior_mean_coef2', posterior_mean_coef2)


    def reconstruct_z_hat_t_k(self, z_tilde_t_k, t, noise_hat_t_k):
        s1 = self.sqrt_inv_alphas_cumprod[t]
        s2 = self.sqrt_inv_alphas_cumprod_minus_one[t]
        s1 = s1.reshape(-1, 1)
        s2 = s2.reshape(-1, 1)
        return s1 * z_tilde_t_k - s2 * noise_hat_t_k


    def q_posterior(self, x_0, x_t, t):
        s1 = self.posterior_mean_coef1[t]
        s2 = self.posterior_mean_coef2[t]
        s1 = s1.reshape(-1, 1)
        s2 = s2.reshape(-1, 1)
        mu = s1 * x_0 + s2 * x_t
        return mu
    def get_variance(self, t):
        if t == 0:
            return 0

        variance = self.betas[t] * (1. - self.alphas_cumprod_prev[t]) / (1. - self.alphas_cumprod[t])
        variance = variance.clip(1e-20)
        return variance

    def step(self, model_output, timestep, sample):
        t = timestep
        pred_original_sample = self.reconstruct_z_hat_t_k(sample, t, model_output)
        pred_prev_sample = self.q_posterior(pred_original_sample, sample, t)

        variance = 0
        if t > 0:
            noise = torch.randn_like(model_output, device=model_output.device)
            variance = (self.get_variance(t) ** 0.5) * noise

        pred_prev_sample = pred_prev_sample + variance

        return pred_prev_sample

    def add_noise(self, x_start, x_noise, timesteps):
        s1 = self.sqrt_alphas_cumprod[timesteps]
        s2 = self.sqrt_one_minus_alphas_cumprod[timesteps]

        s1 = s1.reshape(-1, 1, 1)
        s2 = s2.reshape(-1, 1, 1)
        return s1 * x_start + s2 * x_noise

    def __len__(self):
        return self.num_timesteps