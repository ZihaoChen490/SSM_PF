


import numpy as np
from copy import deepcopy

from gluonts.transform import MapTransformation
from gluonts.core.component import validated
import torch



class FourierTransform(MapTransformation):
    """
    Simple Fourier transform.
    """
    @validated()
    def __init__(self, top_k: int = 5, context_length=336):
        self.top_k = top_k
        self.context_length =context_length

    def map_transform(self, data, is_train: bool):
        data = deepcopy(data)
        series = data["target"]
        
        xf = np.fft.rfft(series)
        magnitude = np.abs(xf)
        # Keep top_k frequencies
        idx = np.argsort(-magnitude)[:self.top_k]  # top_k largest
        # Build a small vector with top_k freq real+imag parts
        # or just keep magnitude & phase
        mag_top = magnitude[idx]
        phase_top = np.angle(xf[idx])
        # Flatten them
        fourier_encoded = np.concatenate([mag_top, phase_top]).astype(np.float32)

        
        padded_fourier = np.zeros(self.context_length, dtype=np.float32)
        length = min(len(fourier_encoded), self.context_length)
        padded_fourier[:length] = fourier_encoded[:length]

        data["fourier_features"] = torch.tensor(padded_fourier)
        return data
