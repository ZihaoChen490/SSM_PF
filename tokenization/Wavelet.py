import pywt  # For wavelet, pip install PyWavelets if needed
from copy import deepcopy
from gluonts.transform import MapTransformation
import numpy as np
from gluonts.core.component import validated
import torch

class WaveletTransform(MapTransformation):
    """
    Discrete wavelet transform - store wavelet coefficients
    as wavelet_features.
    """
    @validated()
    def __init__(self, wavelet_name="db1", level=1, context_length=336):
        self.wavelet_name = wavelet_name
        self.level = level
        self.context_length = context_length

    def map_transform(self, data, is_train: bool):
        data = deepcopy(data)
        series = data.get("past_target", data["target"])  # Use "target" if "past_target" isn't available

        coeffs = pywt.wavedec(series, wavelet=self.wavelet_name, level=self.level)
        wavelet_encoded = np.concatenate(coeffs).astype(np.float32)
        # Convert to torch.Tensor directly
        wavelet_tensor = torch.tensor(wavelet_encoded)

        # Store in data under "wavelet_features"
        data["wavelet_features"] = wavelet_tensor
        # # Pad or truncate to context_length
        # padded_wavelet = np.zeros(self.context_length, dtype=np.float32)
        # length = min(len(wavelet_encoded), self.context_length)
        # padded_wavelet[:length] = wavelet_encoded[:length]

        # data["wavelet_features"] = padded_wavelet
        return data

