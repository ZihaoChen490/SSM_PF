import numpy as np
from copy import deepcopy

from gluonts.transform import MapTransformation
from gluonts.core.component import validated

import torch



try:
    from dtaidistance import dtw
except ImportError:
    raise ImportError(
        "Please install dtaidistance (pip install dtaidistance) "
        "for DTW-based tokenization."
    )

class DTWTokenization(MapTransformation):
    """
    Tokenization based on DTW distances to a set of reference time series.

    For each sample's 'past_target', we compute the DTW distance
    to each reference series, storing these distances in 'dtw_features'.

    This is a single-sample transform, so we cannot do a full NxN
    distance matrix. Instead, we rely on a small 'reference_series' list.
    """

    @validated()
    def __init__(
        self,
        reference_series: list,  # list of 1D numpy arrays, your "codebook" or prototypes
        max_ref: int = 5,
        normalize: bool = True,
    ):
        """
        Parameters
        ----------
        reference_series : list of 1D np.ndarray
            The set of reference time series to compare against.
        max_ref : int
            If you pass more references than max_ref, we only take the first 'max_ref'
            to control feature dimension growth.
        normalize : bool
            Whether to normalize each sample's past_target before DTW to reduce scale differences.
        """
        self.reference_series = reference_series[:max_ref]
        self.normalize = normalize
        #self.context_length = context_length

    def map_transform(self, data, is_train: bool):
        data = deepcopy(data)

        y = data["past_target"]
        if len(y) == 0:
            # In case of empty or invalid input
            data["dtw_features"] = np.zeros(len(self.reference_series), dtype=np.float32)
            return data

        # Optional simple normalization: (y - mean) / std
        if self.normalize:
            mean_y = np.mean(y)
            std_y = np.std(y) + 1e-8
            y_norm = (y - mean_y) / std_y
        else:
            y_norm = y

        dist_list = []
        for ref in self.reference_series:
            # Normalize reference as well (to keep scale consistent)
            if self.normalize:
                mean_r = np.mean(ref)
                std_r = np.std(ref) + 1e-8
                ref_norm = (ref - mean_r) / std_r
            else:
                ref_norm = ref

            # Compute DTW distance
            dist = dtw.distance(y_norm, ref_norm)
            dist_list.append(dist)

        data["dtw_features"] = torch.tensor(np.array(dist_list, dtype=np.float32))
        return data
