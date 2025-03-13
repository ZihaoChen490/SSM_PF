import torch
from torch import nn
from einops import rearrange
from torch.nn import functional as F

from gluonts.torch.model.predictor import PyTorchPredictor

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import torch
from gluonts.torch.util import lagged_sequence_values
from utils.train_utils import get_lags_for_freq, extract
import numpy as np

from typing import Optional

import numpy as np
import pandas as pd
import functools
import torch


from .TimeSeriesTransformer import TimeSeriesTransformer
from arch.StateSpaceModel import BackboneModel, DynamightDisciminator, DynamightEncoder
#from .flowBlock import ConditionalFlow
from arch.god_dynamight.LatentRewardModel import LatentRewardModel
# Optionally, you might also define a policy (controller) that operates in latent space:
class LatentPolicy(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim=128):
        super(LatentPolicy, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()  # if actions are bounded
        )
    def forward(self, latent):
        return self.fc(latent)



# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import torch
from gluonts.torch.model.predictor import PyTorchPredictor
from gluonts.torch.util import lagged_sequence_values

from arch.StateSpaceModel import BackboneModel, DynamightEncoder
from arch.god_dynamight.LatentConsistentModel import god_dynamight,PREDICTION_INPUT_NAMES

from utils import get_lags_for_freq

import torch.nn.functional as F
PREDICTION_INPUT_NAMES = PREDICTION_INPUT_NAMES + ["orig_past_target"]

class god_dynamight_cond(god_dynamight):
    def __init__(self, backbone_parameters, timesteps, diffusion_scheduler,
                 context_length, prediction_length, num_feat_dynamic_real=0,
                 num_feat_static_cat=0, num_feat_static_real=0, cardinalities=None,
                 freq=None, normalization="none", use_features=True, use_lags=True,
                 lr=1e-3, init_skip=True, noise_observed=True, action_dim=1,pretrain_mode=True):
        super().__init__(backbone_parameters, timesteps, diffusion_scheduler,
                         context_length, prediction_length, num_feat_dynamic_real,
                         num_feat_static_cat, num_feat_static_real, cardinalities,
                         freq, normalization, use_features, use_lags, lr, init_skip,
                         pretrain_mode=False)

        latent_dim = 55  # For example, choose an appropriate latent dimension.
        self.latent_reward_model = LatentRewardModel(latent_dim, hidden_dim=128).to(self.device)
        self.policy = LatentPolicy(latent_dim, action_dim, hidden_dim=128).to(self.device)




        
    def _extract_features(self, data):
        self.use_features = True
        device = next(self.parameters()).device
        prior = data["past_target"][:, : -self.context_length]
        context = data["past_target"][:, -self.context_length :]
        context_observed = data["past_observed_values"][:, -self.context_length :]
        scaled_context, scale = self.scaler(context, context_observed)
        features = []
        # print('prior', prior.shape)
        # print('context', context.shape)
        # print('context_observed', context_observed.shape)
        scaled_prior = prior / scale
        scaled_future = data["future_target"] / scale
        #print('data',data.keys())
        scaled_orig_context = (data["orig_past_target"][:, -self.context_length :]) / scale

        x = torch.cat([scaled_orig_context, scaled_future], dim=1)
        observation_mask = torch.zeros_like(x, device=device)
        observation_mask[:, : -self.prediction_length] = data[
            "past_observed_values"
        ][:, -self.context_length :].data
        x_past = torch.cat([scaled_context, torch.zeros_like(scaled_future)], dim=1).clone()

        assert x.size() == x_past.size()
        time_features = []
        if data["feat_static_cat"] is not None:
            time_features.append(self.embedder(data["feat_static_cat"]))
        if data["feat_static_real"] is not None:
            time_features.append(data["feat_static_real"])
        static_feat = torch.cat(
            time_features,
            dim=1,
        )
        expanded_static_feat = static_feat.unsqueeze(1).expand(
            -1, x.shape[1], -1
        )
        #print('self.use_features',self.use_features)
        if self.use_features:
            features.append(expanded_static_feat)
            time_features = []
            if data["past_time_feat"] is not None:
                time_features.append(data["past_time_feat"][:, -self.context_length :])
            if data["future_time_feat"] is not None:
                time_features.append(data["future_time_feat"])
            features.append(torch.cat(time_features, dim=1))
        lags = lagged_sequence_values(self.lags_seq,scaled_prior,torch.cat([scaled_context, scaled_future], dim=1),dim=1,       )
        if self.use_lags:
            #features.append(lags)
            x = torch.cat([x[:, :, None], lags], dim=-1)
        #features.append(x_past[:,:, None])
        features.append(observation_mask[:,:, None])
        features = torch.cat(features, dim=-1)
        
        
        return x, scale[:,:, None], features







    def step(self, x, t, features, loss_mask):
        noise = torch.randn_like(x)
        if not self.noise_observed:
            noise = (1 - loss_mask) * x + noise * loss_mask

        num_eval = loss_mask.sum()
        sq_err, _, _ = self.p_losses(
            x,
            t,
            features,
            loss_type="l2",
            reduction="none",
            noise=noise,
        )

        if self.noise_observed:
            elbo_loss = sq_err.mean()
        else:
            sq_err = sq_err * loss_mask
            elbo_loss = sq_err.sum() / (num_eval if num_eval else 1)
        return elbo_loss



    def training_step(self, data, idx):
        assert self.training is True
        device = next(self.encoder.parameters()).device
        if self.pretrain_mode:
            pretrain_loss = self.autoencoder_training_step(data, idx)
            return {"loss": pretrain_loss, "pretrain_loss": pretrain_loss}
        else:
            x, _, features = self._extract_features(data)
            # Last dim of features has the observation mask
            observation_mask = features[..., -1:]
            loss_mask = 1 - observation_mask
            t = torch.randint( 0, self.timesteps, (x.shape[0],), device=device ).long()

            elbo_loss = self.step(x, t, features, loss_mask)
            self.log("diffusion_loss", elbo_loss)

            return {
                "loss": elbo_loss,
                "elbo_loss": elbo_loss,
            }

    def validation_step(self, data, idx):
        device = next(self.parameters()).device

        x, _, features = self._extract_features(data)

        # Last dim of features has the observation mask
        observation_mask = features[..., -1:]
        loss_mask = 1 - observation_mask

        val_loss = 0.0
        for i in range(self.timesteps):
            t = torch.full((x.shape[0],), i, device=device).long()

            val_loss += self.step(x, t, features, loss_mask)

        val_loss /= self.timesteps

        return {
            "diffusion_loss": val_loss,
            "elbo_loss": val_loss,
        }

    @torch.no_grad()
    def forecast(self, observation, observation_mask, features=None):
        device = next(self.denoiser.parameters()).device
        batch_size, length, ch = observation.shape

        seq = torch.randn_like(observation)

        for i in reversed(range(0, self.timesteps)):
            if not self.noise_observed:
                seq = observation_mask * observation + seq * (
                    1 - observation_mask
                )

            seq = self.p_sample(
                seq,
                torch.full((batch_size,), i, device=device, dtype=torch.long),
                i,
                features,
            )
        seq=self.decoder(seq, features)
        return seq

    def forward(
        self,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        feat_static_cat: torch.Tensor = None,
        feat_static_real: torch.Tensor = None,
        past_time_feat: torch.Tensor = None,
        future_time_feat: torch.Tensor = None,
        orig_past_target: torch.Tensor = None,
    ):
        # This is only used during prediction
        device = next(self.denoiser.parameters()).device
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
            orig_past_target=orig_past_target.to(device),
            future_target=torch.zeros(
                past_target.shape[0], self.prediction_length, device=device
            ),
            past_observed_values=past_observed_values.to(device)
            if past_observed_values is not None
            else None,
            future_time_feat=future_time_feat.to(device)
            if future_time_feat is not None
            else None,
        )

        observation, scale, features = self._extract_features(data)
        observation = observation.to(device)
        batch_size, length, ch = observation.shape
        observation_mask = features[..., -1:]

        pred = self.forecast(
            observation=observation,
            observation_mask=observation_mask,
            features=features,
        )

        pred = pred * scale

        return pred[:, None, length - self.prediction_length :, 0]

    def latent_rl_step(self, x, t, features):
        """
        A single step in latent space for RL.
        This function first computes the latent state using your encoder/denoiser,
        then uses the policy to choose an action, and finally predicts a reward.
        """
        # Compute latent state from encoder/denoiser
        if self.mode == 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t, features=features)
            latent = mu  # or use a sample from N(mu, exp(0.5*log_var))
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
            latent = torch.gather(mu, 2, comp_idx).squeeze(2)
        
        # For simplicity, take the latent representation for the first time step.
        latent_state = latent[:, 0, :]  # shape: [B, latent_dim]
        
        # Policy chooses an action given the latent state.
        action = self.policy(latent_state)
        
        # The reward model predicts the reward for that latent state.
        reward = self.latent_reward_model(latent_state)
        
        return latent_state, action, reward

    def get_predictor(self, input_transform, batch_size=40, device=None):
        return PyTorchPredictor(
            prediction_length=self.prediction_length,
            input_names=PREDICTION_INPUT_NAMES,
            prediction_net=self,
            batch_size=batch_size,
            input_transform=input_transform,
            device=device,
        )

