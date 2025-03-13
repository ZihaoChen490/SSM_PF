# SPDX-License-Identifier: Apache-2.0
import os
import tarfile
from pathlib import Path
from urllib import request

from gluonts.dataset.common import load_datasets
from gluonts.dataset.repository.datasets import get_dataset, get_download_path
from gluonts.dataset.common import Map, TrainDatasets
import pandas as pd

default_dataset_path: Path = get_download_path() / "datasets"
wiki2k_download_link: str = "https://github.com/awslabs/gluonts/raw/b89f203595183340651411a41eeb0ee60570a4d9/datasets/wiki2000_nips.tar.gz"  # noqa: E501

import pandas as pd
def timestamp_to_index(sample):
    """
    Convert the sample's 'start' field (which can be a string, Timestamp, or pd.Period)
    to a numerical global index.
    For daily data, this returns the number of days since the Unix epoch.
    """
    start_value = sample["start"]
    #print('start_value:',start_value)
    if isinstance(start_value, pd.Period):
        ts = start_value.to_timestamp()
    else:
        ts = pd.Timestamp(start_value)
    # For daily data: 86400 seconds per day.
    global_idx = int(ts.timestamp() // 86400)
    return global_idx


def get_gts_dataset(dataset_name):
    if dataset_name == "wiki2000_nips":
        wiki_dataset_path = default_dataset_path / dataset_name
        Path(default_dataset_path).mkdir(parents=True, exist_ok=True)
        if not wiki_dataset_path.exists():
            tar_file_path = wiki_dataset_path.parent / f"{dataset_name}.tar.gz"
            request.urlretrieve(wiki2k_download_link, tar_file_path)
            with tarfile.open(tar_file_path) as tar:
                tar.extractall(path=wiki_dataset_path.parent)
            os.remove(tar_file_path)
        ds = load_datasets(
            metadata=wiki_dataset_path / "metadata",
            train=wiki_dataset_path / "train",
            test=wiki_dataset_path / "test",
        )
    else:
        ds = get_dataset(dataset_name)
    
    # Inject custom metadata for global_start_idx and ensure item_id exists.
    ds = inject_custom_metadata(ds, key="global_start_idx", value_fn=timestamp_to_index)
    return ds

def add_custom_metadata(dataset, key, value_fn):
    """
    Add a custom metadata key to each sample in the dataset.
    
    Parameters
    ----------
    dataset : dict or DatasetCollection
        A GluonTS dataset (as returned by load_datasets or get_dataset) which has
        partitions like "train" and "test".
    key : str
        The key name under which to store the custom metadata.
    value_fn : callable
        A function that takes a sample (a dict) and returns the value to store.
    
    Returns
    -------
    dataset
        The dataset with updated partitions as lists of dictionaries.
    """
    # We assume that dataset has attributes "train" and "test".
    for partition in ["train", "test"]:
        if hasattr(dataset, partition):
            # Convert the partition to a list of dictionaries.
            samples = list(getattr(dataset, partition))
            updated_samples = []
            for sample in samples:
                # Ensure sample is a dict (if it isn't, make a copy)
                sample_dict = dict(sample)
                sample_dict[key] = value_fn(sample_dict)
                updated_samples.append(sample_dict)
            setattr(dataset, partition, updated_samples)
    return dataset


def add_custom_metadata_to_sample(sample, key, value_fn):
    """
    Given a sample (a dict), return a new sample with an extra key computed by value_fn.
    Also ensure that 'item_id' is present. If missing, generate a default using the 'start' field.
    """
    new_sample = sample.copy()
    new_sample[key] = value_fn(new_sample)
    if "item_id" not in new_sample:
        # Generate a default based on the start time (if available)
        new_sample["item_id"] = f"item_{new_sample.get('start', 'unknown')}"
    return new_sample


def inject_custom_metadata(dataset, key, value_fn):
    """
    Injects a custom metadata key into every sample of a GluonTS dataset using a lazy Map.
    
    Parameters
    ----------
    dataset : TrainDatasets
        A GluonTS dataset with attributes 'metadata', 'train', and optionally 'test'.
    key : str
        The name of the field to add.
    value_fn : callable
        A function that computes the value for that field from a sample.
        
    Returns
    -------
    TrainDatasets
        A new TrainDatasets object with the same metadata, with train (and test)
        wrapped in a Map that adds the custom metadata.
    """
    new_train = None
    new_test = None

    if dataset.train is not None:
        new_train = Map(lambda sample: add_custom_metadata_to_sample(sample, key, value_fn),
                        dataset.train)
    if dataset.test is not None:
        new_test = Map(lambda sample: add_custom_metadata_to_sample(sample, key, value_fn),
                       dataset.test)
    
    return TrainDatasets(metadata=dataset.metadata, train=new_train, test=new_test)
