from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


def is_tensor(x):
    return isinstance(x, torch.Tensor)


class BaseOutput(OrderedDict):
    """
    A simplified version of BaseOutput without external dependencies.
    Behaves like a dictionary but is intended to store model outputs in a structured manner.
    """

    def to_tuple(self):
        return tuple(self.values())

    def __getitem__(self, k):
        if isinstance(k, str):
            return super().__getitem__(k)
        else:
            return self.to_tuple()[k]


@dataclass
class DecoderOutput(BaseOutput):
    """
    Output of the decoder.
    """
    sample: torch.Tensor
    commit_loss: Optional[torch.FloatTensor] = None


@dataclass
class VQEncoderOutput(BaseOutput):
    """
    Output of the encode method.
    """
    latents: torch.Tensor
