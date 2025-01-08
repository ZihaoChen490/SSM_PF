# sampler.py

import torch
import torch.nn.functional as F
from sampler.observation_guidance import latentGuidance
from arch.god_dynamight import god_dynamight
class ConsistencyGuidance(latentGuidance):
    def __init__(
        self,
        model: god_dynamight,
        prediction_length: int,
        scale: float = 1.0,
        num_samples: int = 1,
        guidance: str = "quantile",
        missing_scenario: str = "none",
        missing_values: int = 0,
        consistency_steps: int = 10,  # Number of consistency iterations
        lambda_consistency: float = 0.1,  # Weight for consistency loss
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
        self.consistency_steps = consistency_steps
        self.lambda_consistency = lambda_consistency

    def consistency_loss(self, y_pred, y_consistency):
        return F.mse_loss(y_pred, y_consistency)

    def _reverse_consistency_sampling(self, observation, observation_mask, features, base_scale):
        device = observation.device
        batch_size = observation.shape[0]
        seq = torch.randn_like(observation)

        for step in range(self.consistency_steps):
            t = torch.randint(0, self.model.timesteps, (batch_size,), device=device).long()
            y_pred = self.model.p_sample(seq, t, step, features)
            consistency_target = self.model.fast_denoise(seq, t, features)
            loss = self.consistency_loss(y_pred, consistency_target)
            grad = torch.autograd.grad(loss, y_pred, retain_graph=True)[0]  # Shape: same as y_pred

            # Update the sequence based on consistency
            seq = y_pred - self.lambda_consistency * grad  # Simplified update
            # Note: Proper gradient handling may require more sophisticated approaches

        return seq

    def guide(self, observation, observation_mask, features, base_scale):
        return self._reverse_consistency_sampling(
            observation, observation_mask, features, base_scale
        )
