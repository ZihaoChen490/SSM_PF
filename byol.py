import copy
import utils
import torch
import numpy as np
from einops import rearrange


class DiffusionBYOL(torch.nn.Module):
    def __init__(self, encoder, denoiser, noise_scheduler):
        super().__init__()
        # online network
        self.online_encoder = encoder
        self.denoiser = denoiser
        self.noise_scheduler = noise_scheduler
        self.global_step = 0
        # target network
        self.target_encoder = copy.deepcopy(encoder)

        # stop gradient
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    def trainable_parameters(self):
        r"""Returns the parameters that will be updated via an optimizer."""
        return list(self.online_encoder.parameters()) + list(self.denoiser.parameters())

    @torch.no_grad()
    def update_target_network(self, mm):
        r"""Performs a momentum update of the target network's weights.

        Args:
            mm (float): Momentum used in moving average update.
        """
        assert 0.0 <= mm <= 1.0, "Momentum needs to be between 0.0 and 1.0, got %.5f" % mm
        for param_q, param_k in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(mm).add_(param_q.data, alpha=1. - mm)

    def forward(self, online_x, target_x, label=None):
        # forward online network
        online_y, pred = self.online_encoder(online_x)

        # forward target network
        with torch.no_grad():
            target_y, _ = self.target_encoder(target_x)
            target_y = target_y.detach()

        b, n, c = target_y.shape
        kernel_size = self.denoiser.num_tokens - 1
        target_y = rearrange(target_y[:, 1:], "b n c -> b c n ()")
        unfolded_future = torch.nn.functional.unfold(target_y, kernel_size=(kernel_size, 1))
        unfolded_future = rearrange(unfolded_future, "b (c k) n -> (b n) k c", k=kernel_size)
        # add noise
        noise = torch.randn(unfolded_future.shape, device=unfolded_future.device)
        #print('noise', noise.shape)
        timesteps = torch.randint(0, self.noise_scheduler.num_timesteps, (unfolded_future.shape[0],), device=unfolded_future.device).long()
        noisy_future = self.noise_scheduler.add_noise(unfolded_future, noise, timesteps)

        # prepare input
        reshape_online_y = rearrange(online_y[:, :-kernel_size], "b n c -> (b n) () c")
        denoiser_input = torch.cat((reshape_online_y, noisy_future), dim=1)
        pred_noise = self.denoiser(denoiser_input, timesteps)

        # loss
        loss = torch.nn.functional.mse_loss(pred_noise[:, 1:], noise)
        

        if label is not None:
            loss_linear_eval = torch.nn.functional.cross_entropy(pred, label)
            return loss, loss_linear_eval, pred

        return loss