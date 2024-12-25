

import numpy as np
from gluonts.transform import MapTransformation
from gluonts.core.component import validated
from copy import deepcopy

class BubbleDecompositionTokenization(MapTransformation):
    """
    Tokenization based on bubble (spike) decomposition.

    We search for up to `max_bubbles` local high-energy windows
    in `past_target` of size `w`, remove them from the residual,
    and store bubble info as features.
    """
    @validated()
    def __init__(
        self,
        window_size: int = 5,   # w
        p: int = 2,
        max_bubbles: int = 5,
        energy_threshold: float = 0.01,
        context_length: int = 336,
    ):
        self.window_size = window_size
        self.p = p
        self.max_bubbles = max_bubbles
        self.energy_threshold = energy_threshold
        self.context_length = context_length

    def map_transform(self, data, is_train: bool):
        data = deepcopy(data)
        # We'll assume "past_target" is the relevant time series segment
        y = data["target"]

        # Safeguard for short series
        if len(y) < 1:
            data["bubble_features"] = np.zeros(2*self.max_bubbles, dtype=np.float32)
            return data

        # Step 1: total energy
        residual = np.copy(y)
        total_energy = np.sum(np.abs(residual)**self.p)

        bubbles = []
        for _ in range(self.max_bubbles):
            # Slide window to find max local energy
            best_start = None
            best_energy = 0.0
            for start_idx in range(len(residual) - self.window_size + 1):
                window_vals = residual[start_idx : start_idx + self.window_size]
                local_energy = np.sum(np.abs(window_vals)**self.p)
                if local_energy > best_energy:
                    best_energy = local_energy
                    best_start = start_idx

            # Check if best_energy is significant
            if best_energy < self.energy_threshold * total_energy:
                break

            # Extract bubble
            bubble_slice = np.zeros_like(residual)
            bubble_slice[best_start : best_start + self.window_size] = residual[
                best_start : best_start + self.window_size
            ]

            # Info: location + amplitude (example)
            bubble_info = {
                "start": best_start,
                "end": best_start + self.window_size,
                "amplitude": float(np.max(np.abs(bubble_slice[best_start : best_start + self.window_size]))),
            }
            bubbles.append(bubble_info)

            # Subtract from residual
            residual[best_start : best_start + self.window_size] -= bubble_slice[best_start : best_start + self.window_size]

        # Optionally store the final residual if you want
        data["bubble_residual"] = residual.astype(np.float32)

        # Build a simple embedding: (start, amplitude) for each bubble, up to max_bubbles
        # [ start_1, amp_1, start_2, amp_2, ... ] with zero-padding
        embed = []
        for i, b in enumerate(bubbles[:self.max_bubbles]):
            embed.append(b["start"])
            embed.append(b["amplitude"])

        # Pad if fewer than max_bubbles
        while len(embed) < 2 * self.max_bubbles:
            embed.append(0.0)

        # Now build a time-series vector of length 336
        bubble_aligned = np.zeros(self.context_length, dtype=np.float32)

        # For each discovered bubble, mark the region:
        for b in bubbles:
            start_idx = b["start"]
            end_idx = b["end"]
            if start_idx >= self.context_length:
                break
            bubble_amp = b["amplitude"]
            
            # fill that region with amplitude (or 1.0, or whatever you want)
            # make sure we don't exceed length 336
            region_end = min(end_idx, self.context_length)
            bubble_aligned[start_idx : region_end] = bubble_amp

        data["bubble_features"] = np.array(embed, dtype=np.float32)

        return data
