from aeon.datasets.tsc_datasets import multivariate, univariate
from aeon.datasets import load_classification
import numpy as np


class Dataset:
    def __init__(self, root, name, split="train", transform=None):
        self.root = root

        if name not in univariate and name not in multivariate:
            raise ValueError(f"Dataset {name} not found")
        self.name = name

        if split not in ["train", "test"]:
            raise ValueError(
                f"Split {split} not found, only 'train' and 'test' are supported"
            )

        self.X, self.y, self.metadata = self._load_data()

        self.transform = transform

    def _load_data(self):
        X, y, metadata = load_classification(
            self.name, return_metadata=True, extract_path=self.root
        )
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
        return np.mean(self.X, axis=(0, 2))[:, None], np.std(self.X, axis=(0, 2))[:, None]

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
