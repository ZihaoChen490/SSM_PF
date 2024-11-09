from aeon.datasets.tsc_datasets import multivariate, univariate
from aeon.datasets import load_classification
import numpy as np
import os
from scipy.io import loadmat


class Dataset:
    def __init__(self, root, name, split="train", transform=None):
        self.root = root
        self.name = name
        self.split = split
        if name not in univariate and name not in multivariate and name or f'{name}.zip' in os.listdir(root):
            raise ValueError(f"Dataset {name} not found")
        else:
            self.X, self.y, self.metadata = self._load_data()
        if split not in ["train", "test"]:
            raise ValueError(f"Split {split} not found, only 'train' and 'test' are supported")
        self.transform = transform

    def _load_data(self):
        X, y, metadata = load_classification(
            self.name, return_metadata=True, extract_path=self.root
        )
        if isinstance(y[0],str):
            unique_labels = sorted(set(y))
            label_to_int = {label: idx + 1 for idx, label in enumerate(unique_labels)}
            # Convert the character labels to numeric labels
            y = np.array([label_to_int[label] for label in y])
        X = X.astype(np.float32)
        return X, y, metadata

    def __getitem__(self, idx):
        X, y = self.X[idx], self.y[idx]
        y = int(y) - 1 # labels start at 1
        if self.transform:
            X = self.transform(X)
        return X, y

    def __len__(self):
        return len(self.X)
    
    def get_mean_std(self):
        return np.mean(self.X, axis=1, keepdims=True), np.std(self.X, axis=1, keepdims=True)



class TimeSeriesPairWrapper(Dataset):
    """Generate mini-batch pairs on time series data with selected actions."""
    
    def __init__(self, root, name, split="train", transform=None, transform_list=None):
        super(TimeSeriesPairWrapper,self).__init__(root, name, split, transform)
        self.transform_list = transform_list
        self.current_action_index = None  # Default to no action applied

    def set_action(self, index):
        """Set the current action (transform) by index for pairwise augmentation."""
        self.current_action_index = index

    def __getitem__(self, idx):
        # Get the original time series and its target using the parent class method
        time_series, target = super().__getitem__(idx)
        time_series = time_series.transpose(1,0)
        #print('target',target)
        # Generate the pair
        #print('time_series',time_series.shape)
        #self.current_action_index=6
        time_series_pair = [time_series, time_series]
        # Apply the action (transformation) to both elements of the pair
        if self.current_action_index is not None and self.transform_list:
            transform = self.transform_list[self.current_action_index]
            #print('transform',transform)
            time_series_pair = [transform(ts) for ts in time_series_pair]
        #print('time_series_pair',time_series_pair[0].shape)
        # else:
        #     if self.transform:
        #         time_series_pair = [self.transform(ts) for ts in time_series_pair]
        time_series_pair = [ts.astype(np.float32) for ts in time_series_pair]
        #print(time_series_pair[0].shape)            
        # print('np.stack(time_series_pair)',np.stack(time_series_pair).shape)
        # print('np.stack(time_series_pair)',np.stack(time_series_pair).shape)
        # Return the transformed pair, the target, and the action index
        return np.stack(time_series_pair), target#, self.current_action_index



import torch
class NewTimeSeriesPairWrapper(Dataset):
    """Generate mini-batch pairs on time series data with selected actions."""
    
    def __init__(self, dataset, transform_list=None):

        self.dataset = dataset
        self.transform_list = transform_list
        self.current_action_index = None  # Default to no action applied

    def set_action(self, index):
        """Set the current action (transform) by index for pairwise augmentation."""
        self.current_action_index = index

    def __getitem__(self, idx):
        # Get the original time series and its target using the parent class method
        time_series, target = self.dataset[idx]
        #print('target',target)
        # Generate the pair
        #print('time_series',time_series.shape)ß
        self.current_action_index=6
        time_series_pair = [time_series, time_series]
        # Apply the action (transformation) to both elements of the pair
        if self.current_action_index is not None and self.transform_list:
            transform = self.transform_list[self.current_action_index]
            #print('transform',transform)
            time_series_pair = [transform(ts) for ts in time_series_pair]
        # else:
        #     if self.transform:
        #         time_series_pair = [self.transform(ts) for ts in time_series_pair]
        time_series_pair = [ts for ts in time_series_pair]
        #print(time_series_pair[0].shape)            
        #print('torch.hstack(time_series_pair)',np.stack(time_series_pair).shape)
        #print('np.stack(time_series_pair)',np.stack(time_series_pair).shape)
        # Return the transformed pair, the target, and the action index  .transpose(0, 2, 1)
        return np.stack(time_series_pair), target#.transpose(1,0)#, self.current_action_index

    def __len__(self):
        return len(self.dataset)

class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return (x - self.mean) / self.std

class RandomCrop:
    def __init__(self, size):
        self.size = size

    def __call__(self, x):
        #print('int_cropx.shape',x.shape)
        if x.shape[1] < self.size:
            raise ValueError(
                f"Input size {x.shape[1]} is smaller than crop size {self.size}"
            )
        start = np.random.randint(0, x.shape[1] - self.size)
        return x[:, start : start + self.size]
    
class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x
    
    

    

#################################################################
import numpy as np

class Jittering:
    def __init__(self, sigma=0.03):
        self.sigma = sigma

    def __call__(self, x):
        return x + self.sigma * np.random.randn(*x.shape)

class Scaling:
    def __init__(self, sigma=0.1):
        self.sigma = sigma

    def __call__(self, x):
        factor = np.random.normal(loc=1.0, scale=self.sigma, size=(x.shape[0], 1))
        return x * factor

class TimeWarping:
    def __init__(self, sigma=0.2):
        self.sigma = sigma

    def __call__(self, x):
        orig_steps = np.arange(x.shape[1])
        random_warps = np.random.normal(loc=1.0, scale=self.sigma, size=(x.shape[1],))
        warp_steps = np.cumsum(random_warps)
        warp_steps = warp_steps / warp_steps[-1] * (x.shape[1] - 1)
        warped_x = np.empty_like(x)
        for i in range(x.shape[0]):
            warped_x[i] = np.interp(orig_steps, warp_steps, x[i])
        return warped_x

class WindowSlicing:
    def __init__(self, slice_ratio=0.9):
        self.slice_ratio = slice_ratio

    def __call__(self, x):
        if x.shape[1] < int(x.shape[1] * self.slice_ratio):
            raise ValueError(f"Input size {x.shape[1]} is too small for slice ratio {self.slice_ratio}")
        start = np.random.randint(0, int(x.shape[1] * (1 - self.slice_ratio)))
        end = start + int(x.shape[1] * self.slice_ratio)
        sliced_x = np.empty_like(x)
        for i in range(x.shape[0]):
            sliced_x[i] = np.interp(np.linspace(0, x.shape[1], x.shape[1]), np.arange(start, end), x[i, start:end])
        return sliced_x

class Permutation:
    def __init__(self, n_segments=4):
        self.n_segments = n_segments

    def __call__(self, x):
        segments = np.array_split(x, self.n_segments, axis=1)
        np.random.shuffle(segments)
        return np.concatenate(segments, axis=1)

class MagnitudeWarping:
    def __init__(self, sigma=0.2):
        self.sigma = sigma

    def __call__(self, x):
        warp = np.random.normal(loc=1.0, scale=self.sigma, size=(x.shape[1], 1))
        return x * warp.T



class TimeMasking:
    def __init__(self, mask_ratio=0.2):
        self.mask_ratio = mask_ratio

    def __call__(self, x):
        mask = np.ones(x.shape[1], dtype=bool)
        mask[np.random.choice(x.shape[1], int(self.mask_ratio * x.shape[1]), replace=False)] = False
        x[:, ~mask] = 0
        return x

class FrequencyMasking:
    def __init__(self, mask_ratio=0.2):
        self.mask_ratio = mask_ratio

    def __call__(self, x):
        fft = np.fft.rfft(x, axis=1)
        mask = np.ones(fft.shape[1], dtype=bool)
        mask[np.random.choice(fft.shape[1], int(self.mask_ratio * fft.shape[1]), replace=False)] = False
        fft[:, ~mask] = 0
        return np.fft.irfft(fft, axis=1)

class Reverse:
    def __call__(self, x):
        return x[:, ::-1]

class TimeShift:
    def __init__(self, shift_max=0.1):
        self.shift_max = shift_max

    def __call__(self, x):
        shift = int(np.random.uniform(-self.shift_max, self.shift_max) * x.shape[1])
        return np.roll(x, shift, axis=1)
