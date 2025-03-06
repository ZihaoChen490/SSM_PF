# great_explosion_murder_god_dynamight/arch/god_dynamight/LatentRewardModel.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentRewardModel(nn.Module):
    def __init__(self, latent_dim, hidden_dim=128):
        """
        A simple reward model that takes a latent state and outputs a scalar reward.
        Args:
            latent_dim (int): Dimension of the latent space.
            hidden_dim (int): Hidden dimension for the reward network.
        """
        super(LatentRewardModel, self).__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
    
    def forward(self, latent):
        """
        Compute the predicted reward from the latent state.
        Args:
            latent (torch.Tensor): Latent state of shape [B, latent_dim]
        Returns:
            reward (torch.Tensor): Predicted reward of shape [B, 1]
        """
        x = F.relu(self.fc1(latent))
        reward = self.fc2(x)
        return reward
