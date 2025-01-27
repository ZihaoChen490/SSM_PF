import torch
from torch.optim import Optimizer

class LARSWrapper(Optimizer):
    """
    Layer-wise Adaptive Rate Scaling (LARS) optimizer wrapper.
    This wrapper modifies the learning rate based on the norm of the weights
    and gradients for each parameter.
    """

    def __init__(self, optimizer: Optimizer, trust_coefficient: float = 0.001, eps: float = 1e-8):
        """
        Args:
            optimizer (Optimizer): Wrapped optimizer (e.g., Adam, SGD).
            trust_coefficient (float): Scaling coefficient for LARS adjustment.
            eps (float): Small value to prevent division by zero.
        """
        if not isinstance(optimizer, Optimizer):
            raise ValueError(f"Expected an instance of Optimizer, got {type(optimizer)}")
        self.optimizer = optimizer
        self.trust_coefficient = trust_coefficient
        self.eps = eps

    def step(self, closure=None):
        """
        Perform a single optimization step.
        
        Args:
            closure (callable, optional): A closure that reevaluates the model
                                          and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        # Apply LARS adjustment to parameter groups
        for group in self.optimizer.param_groups:
            weight_decay = group.get("weight_decay", 0)
            lr = group["lr"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                # Compute LARS scaling
                param_norm = torch.norm(param.data)
                grad_norm = torch.norm(param.grad.data)

                if param_norm > 0 and grad_norm > 0:
                    lars_scaling = self.trust_coefficient * (param_norm / (grad_norm + param_norm * weight_decay + self.eps))
                    param.grad.data += weight_decay * param.data
                    param.grad.data *= lars_scaling

        # Perform step with the wrapped optimizer
        self.optimizer.step()

        return loss

    def zero_grad(self):
        """Clear the gradients of all optimized parameters."""
        self.optimizer.zero_grad()