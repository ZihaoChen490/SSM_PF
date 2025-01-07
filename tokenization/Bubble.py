

import numpy as np
from gluonts.transform import MapTransformation
from gluonts.core.component import validated
from copy import deepcopy
import torch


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
        max_bubbles: int = 10,
        energy_threshold: float = 0.01,
    ):
        self.window_size = window_size
        self.p = p
        self.max_bubbles = max_bubbles
        self.energy_threshold = energy_threshold
        #self.context_length = context_length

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
        if len(residual) < self.window_size:
            # e.g., skip bubble decomposition or store zeros
            data["bubble_features"] = torch.tensor(np.zeros(2*self.max_bubbles, dtype=np.float32))
            return data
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
            if best_start is None:
                break
            bubble_slice[best_start : best_start + self.window_size] = residual[
                best_start : best_start + self.window_size
            ]
            bubble_wave = y[best_start : best_start + self.window_size].copy()

            # Info: location + amplitude (example)
            bubble_info = {
                    "start": best_start,
                    "end": best_start + self.window_size,
                    "amplitude": float(
                        np.max(
                            np.abs(
                                bubble_slice[best_start : best_start + self.window_size]
                            )
                        )
                    ),
                    "wave": bubble_wave,  # <--- new line
                }
            bubbles.append(bubble_info)

            # Subtract from residual
            residual[best_start : best_start + self.window_size] -= bubble_slice[best_start : best_start + self.window_size]

        # Optionally store the final residual if you want
        data["bubble_residual"] = torch.tensor(residual.astype(np.float32))

        # Build a simple embedding: (start, amplitude) for each bubble, up to max_bubbles
        # [ start_1, amp_1, start_2, amp_2, ... ] with zero-padding
        embed = []
        for i, b in enumerate(bubbles[:self.max_bubbles]):
            embed.append(b["start"])
            embed.append(b["amplitude"])

        # Pad if fewer than max_bubbles
        while len(embed) < 2 * self.max_bubbles:
            embed.append(0.0)

        # # Now build a time-series vector of length 336
        # bubble_aligned = np.zeros(self.context_length, dtype=np.float32)

        # # For each discovered bubble, mark the region:
        # for b in bubbles:
        #     start_idx = b["start"]
        #     end_idx = b["end"]
        #     if start_idx >= self.context_length:
        #         break
        #     bubble_amp = b["amplitude"]
            
        #     # fill that region with amplitude (or 1.0, or whatever you want)
        #     # make sure we don't exceed length 336
        #     region_end = min(end_idx, self.context_length)
        #     bubble_aligned[start_idx : region_end] = bubble_amp

        data["bubble_features"] = torch.tensor(np.array(embed, dtype=np.float32))

        return data , bubbles


import numpy as np
import torch

def debug_bubble_decomposition():
    # 1. Create a BubbleDecompositionTokenization instance
    bubble_transform = BubbleDecompositionTokenization(
        window_size=4,
        p=2,
        max_bubbles=20,
        energy_threshold=0.01,
    )
    # Fake data
    data_entry = {"target": np.random.rand(50).astype(np.float32) * 10}
    transformed, bubbles = bubble_transform.map_transform(data_entry, is_train=True)

    # Retrieve bubble residual
    residual = transformed["bubble_residual"].cpu().numpy()  # It's a torch.tensor
    original = data_entry["target"]
    #residual = original.copy()
    #residual[10:15] -= residual[10:15]  # artificially zero out a region

    # bubbles = [
    #     {
    #         "start": 10, 
    #         "end": 15, 
    #         "amplitude": float(np.max(np.abs(original[10:15]))),
    #         "wave": original[10:15].copy(),
    #     }
    # ]


    plot_bubble_decomposition_with_wave(
        original=original,
        residual=residual,
        bubbles=bubbles,
        window_size=5,
        title="Testing Bubble Decomposition with wave",
        save_path="BubbleDecomposition.png",
    )
import matplotlib.pyplot as plt
import numpy as np

def plot_bubble_decomposition_with_wave(
    original: np.ndarray,
    residual: np.ndarray,
    bubbles: list,
    window_size: int,
    title: str = "Bubble Decomposition (with wave)",
    save_path: str = "BubbleDecomposition.png",
    sigma_scale: float = 0.5,
):
    """
    Plots a decomposition of 'original' into bubbles, plus the residual after bubble extraction,
    and reconstructs each bubble as a Gaussian wave in the bottom subplot.

    Parameters
    ----------
    original : np.ndarray
        The original time-series (1D).
    residual : np.ndarray
        The residual array (same shape as `original`) after bubble extraction.
    bubbles : list of dict
        Each dict should have:
          - "start": int (start index of the bubble window)
          - "end": int (end index, exclusive)
          - "amplitude": float (peak amplitude or max energy of the bubble)
          - "wave": np.ndarray, optional (the wave chunk from original[start:end])
        We'll place a Gaussian at the center of [start, end], with height = amplitude.
    window_size : int
        The window size used to identify the bubble region (for context).
    title : str
        Title for the figure.
    save_path : str
        Where to save the resulting plot.
    sigma_scale : float
        A factor controlling the width of each Gaussian. 
        The standard deviation (sigma) for bubble i is set to: 
          sigma = (end - start) * sigma_scale
        Increase if you want wider bumps.

    Returns
    -------
    None. Saves a figure to `save_path`.
    """

    # === Create the figure with 3 subplots ===
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 8), sharex=True)
    fig.suptitle(title, fontsize=14)

    # Time axis for the original/residual
    time_axis = np.arange(len(original))

    # ~~~ Top Subplot: Original series & bubble waves ~~~
    axes[0].plot(
        time_axis,
        original,
        label="Original Series",
        color="blue",
        linewidth=1.5
    )

    for i, b in enumerate(bubbles):
        start_idx = b["start"]
        end_idx = b["end"]
        bubble_amp = b["amplitude"]

        # Shaded region
        axes[0].axvspan(
            start_idx, 
            end_idx, 
            color="red", 
            alpha=0.15,
            label="Bubble Window" if i == 0 else None
        )

        # If we have the actual wave chunk, plot it
        bubble_wave = b.get("wave", None)
        if bubble_wave is not None:
            bubble_time = np.arange(start_idx, end_idx)
            axes[0].plot(
                bubble_time,
                bubble_wave,
                color="red",
                linewidth=2,
                label="Bubble Wave" if i == 0 else None
            )

        # Optionally annotate amplitude
        bubble_mid = (start_idx + end_idx) // 2
        axes[0].text(
            bubble_mid,
            max(original) * 0.9,
            f"Amp={bubble_amp:.2f}",
            ha="center",
            color="red",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.3)
        )

    axes[0].set_ylabel("Value")
    axes[0].grid(True)
    axes[0].legend(loc="upper left")

    # ~~~ Middle Subplot: Residual after bubble extraction ~~~
    axes[1].plot(
        time_axis,
        residual,
        label="Residual",
        color="green",
        linewidth=1.5
    )
    axes[1].set_ylabel("Value")
    axes[1].grid(True)
    axes[1].legend(loc="upper left")

    # ~~~ Bottom Subplot: Reconstruct each bubble as a Gaussian bump ~~~
    # We'll build a single "gaussian_reconstruct" for the sum of all bubbles.
    # Then also optionally plot each individual Gaussian in a faint color to see them.

    gaussian_reconstruct = np.zeros_like(original, dtype=np.float32)

    for i, b in enumerate(bubbles):
        start_idx = b["start"]
        end_idx = b["end"]
        amplitude = b["amplitude"]

        # Define a center & sigma for the Gaussian
        center = (start_idx + end_idx) / 2.0
        length = max(1, end_idx - start_idx)
        sigma = length * sigma_scale  # you can tweak sigma_scale

        # Create an individual line for this bubble
        bubble_gaussian_line = np.zeros_like(original, dtype=np.float32)

        # For each point x in the time axis, add the Gaussian
        for x in range(len(original)):
            offset = (x - center)
            # Gaussian with peak = amplitude
            bubble_height = amplitude * np.exp(-0.5 * (offset / sigma)**2)
            bubble_gaussian_line[x] = bubble_height
            gaussian_reconstruct[x] += bubble_height

        # Plot the individual bubble's Gaussian
        axes[2].plot(
            time_axis,
            bubble_gaussian_line,
            label=f"Bubble {i}",
            linewidth=1.0,
            alpha=0.7
        )

    # Now also plot the combined sum
    axes[2].plot(
        time_axis,
        gaussian_reconstruct,
        label="Sum of All Gaussians",
        color="black",
        linewidth=2.0
    )

    axes[2].set_xlabel("Time Index")
    axes[2].set_ylabel("Gaussian Bumps")
    axes[2].grid(True)
    axes[2].legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)



if __name__ == "__main__":
    debug_bubble_decomposition()
