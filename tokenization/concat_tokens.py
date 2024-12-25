import numpy as np
import torch
from copy import deepcopy

from gluonts.transform import MapTransformation
from gluonts.core.component import validated
from gluonts.dataset.field_names import FieldName


class BubbleEncoding(MapTransformation):
    """
    A conceptual 'bubble' encoding for demonstration.
    Suppose we do a simple sliding-window local average
    and store it as bubble_features.
    """
    @validated()
    def __init__(self, window_size: int = 5):
        self.window_size = window_size

    def map_transform(self, data, is_train: bool):
        data = deepcopy(data)
        series = data["past_target"]  # or data[FieldName.TARGET]
        
        # Example "bubble" - a moving average
        # You can replace with your own “bubble” logic.
        bubble_encoded = []
        for i in range(len(series)):
            left = max(0, i - self.window_size//2)
            right = min(len(series), i + self.window_size//2 + 1)
            bubble_encoded.append(np.mean(series[left:right]))
        
        data["bubble_features"] = np.array(bubble_encoded, dtype=np.float32)
        return data


def bubble_decompose_time_series(y, w, p=2, max_bubbles=5, energy_threshold=0.01):
    """
    y: 1D array, the time series
    w: window size for localized energy
    p: exponent for energy measure
    max_bubbles: max number of spikes to extract
    energy_threshold: stop if next spike's energy < threshold * total energy
    """

    spikes = []
    residual = np.copy(y)
    total_energy = np.sum(np.abs(y)**p)

    for i in range(max_bubbles):
        # 1) Slide window to find max local energy
        best_t = None
        best_energy = 0.0
        for start_t in range(len(residual) - w + 1):
            window_vals = residual[start_t : start_t + w]
            local_energy = np.sum(np.abs(window_vals)**p)
            if local_energy > best_energy:
                best_energy = local_energy
                best_t = start_t

        # Check if best_energy is significant
        if best_energy < energy_threshold * total_energy:
            break  # no more significant bubbles

        # 2) Extract the bubble
        bubble_vals = np.zeros_like(residual)
        bubble_vals[best_t : best_t + w] = residual[best_t : best_t + w]

        # Store bubble info (location, amplitude, shape, etc.)
        bubble_info = {
            "location": (best_t, best_t + w),
            "amplitude": np.max(np.abs(bubble_vals[best_t : best_t + w])),
            "energy": best_energy,
            "bubble_signal": bubble_vals[best_t : best_t + w].copy(),
        }
        spikes.append(bubble_info)

        # 3) Subtract bubble from the residual
        residual[best_t : best_t + w] -= bubble_vals[best_t : best_t + w]

    return spikes, residual

def build_spike_embeddings(spikes, max_bubbles=5):
    """
    Return a fixed-length embedding vector that includes
    up to 'max_bubbles' spikes. Example approach:
    [ loc_first_spike, amp_first_spike, loc_second_spike, amp_second_spike, ... ]
    plus zero-padding if fewer than max_bubbles are found.
    """
    emb = []
    for i, sp in enumerate(spikes[:max_bubbles]):
        # location start + amplitude for demonstration
        emb.append(sp["location"][0])  # or a scaled location 
        emb.append(sp["amplitude"])

    # pad if fewer than max_bubbles
    while len(emb) < 2*max_bubbles:
        emb.append(0.0)

    return np.array(emb, dtype=np.float32)





class PatchTokenization(MapTransformation):
    """
    Example patch-based tokenization: chunk 'past_target' into patches
    and flatten them.
    """
    @validated()
    def __init__(self, patch_size: int = 16):
        self.patch_size = patch_size

    def map_transform(self, data, is_train: bool):
        data = deepcopy(data)
        series = data["past_target"]
        
        # Break into patches
        num_patches = len(series) // self.patch_size
        patches = []
        for i in range(num_patches):
            patch = series[i*self.patch_size:(i+1)*self.patch_size]
            patches.append(patch)
        if len(series) % self.patch_size != 0:
            # leftover
            leftover = series[num_patches*self.patch_size:]
            patches.append(leftover)
        
        # Flatten all patches and concatenate
        patch_tokens = np.concatenate([p for p in patches]).astype(np.float32)
        data["patch_features"] = patch_tokens
        return data






class ConcatMultiRepresentations(MapTransformation):
    """
    Gathers multiple feature fields (bubble, wavelet, etc.)
    and stacks them into a single multi-modal embedding.
    """
    @validated()
    def __init__(self, fields_to_concat):
        """
        fields_to_concat: list of field names 
          e.g. ["bubble_features", "wavelet_features", ...]
        """
        self.fields_to_concat = fields_to_concat

    def map_transform(self, data, is_train: bool):
        data = deepcopy(data)
        feat_arrays = []
        for field in self.fields_to_concat:
            arr = data.get(field, None)
            if arr is not None:
                feat_arrays.append(arr)
            else:
                # Handle missing fields gracefully
                feat_arrays.append(np.array([], dtype=np.float32))
        # Concat on last dimension or flatten
        multi_embed = np.concatenate([arr.flatten() for arr in feat_arrays]).astype(np.float32)
        
        # store final embedding
        data["multi_modal_features"] = multi_embed

        return data




