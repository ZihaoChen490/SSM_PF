# SPDX-License-Identifier: Apache-2.0
import os
import tarfile
from pathlib import Path
from urllib import request

from gluonts.dataset.common import load_datasets
from gluonts.dataset.repository.datasets import materialize_dataset, get_download_path, JsonLinesWriter
from gluonts.dataset import DatasetWriter

from gluonts.dataset.common import Map, TrainDatasets
import pandas as pd

default_dataset_path: Path = get_download_path() / "datasets"
wiki2k_download_link: str = "https://github.com/awslabs/gluonts/raw/b89f203595183340651411a41eeb0ee60570a4d9/datasets/wiki2000_nips.tar.gz"  # noqa: E501
default_dataset_writer = JsonLinesWriter()

import pandas as pd
from typing import Optional





def get_dataset(
    dataset_name: str,
    path: Path = default_dataset_path,
    regenerate: bool = False,
    dataset_writer: DatasetWriter = default_dataset_writer,
    prediction_length: Optional[int] = None,
) -> TrainDatasets:
    """
    Get a repository dataset.
    Returns
    -------
        Dataset obtained by either downloading or reloading from local file.
    """
    dataset_path = materialize_dataset(
        dataset_name,
        path,
        regenerate,
        dataset_writer,
        prediction_length,
    )

    return load_datasets(
        metadata=dataset_path,
        train=dataset_path / "train",
        test=dataset_path / "test",
    )



# New function: get_gts_dataset_csv
def get_gts_dataset_csv(dataset_name: str, prediction_length: int):
    """
    Downloads and materializes the GluonTS dataset using get_gts_dataset,
    then converts its train and test partitions into CSV files saved in the same directory.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset.
    prediction_length : int
        The prediction length to be used.
    
    Returns
    -------
    ds : TrainDatasets
        The loaded GluonTS dataset.
    """
    # Load the dataset using your existing function.
    ds = get_gts_dataset(dataset_name, prediction_length)
    
    # The dataset is stored under default_dataset_path/dataset_name.
    dataset_path = default_dataset_path / dataset_name
    dataset_path.mkdir(parents=True, exist_ok=True)

    def samples_to_csv(samples, csv_path):
        data = []
        for sample in samples:
            # Ensure each sample has an 'item_id'
            item_id = sample.get("item_id", f"item_{sample.get('start', 'unknown')}")
            # Convert the target (time series data) to a comma-separated string.
            target_str = ",".join(map(str, sample["target"]))
            data.append({
                "item_id": item_id,
                "start": sample.get("start"),
                "target": target_str,
            })
        df = pd.DataFrame(data)
        df.to_csv(csv_path, index=False)
        print(f"Saved CSV to: {csv_path}")

    # Save train partition as CSV.
    if ds.train is not None:
        train_samples = list(ds.train)
        train_csv_path = dataset_path / "train.csv"
        samples_to_csv(train_samples, train_csv_path)
    
    # Save test partition as CSV.
    if ds.test is not None:
        test_samples = list(ds.test)
        test_csv_path = dataset_path / "test.csv"
        samples_to_csv(test_samples, test_csv_path)
    
    return ds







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


def get_gts_dataset(dataset_name, prediction_length):
    #print('input_prediction_length',prediction_length)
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
            test=wiki_dataset_path / "test", )
    else:
        ds = get_dataset(dataset_name, prediction_length=prediction_length, regenerate=True)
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
    new_sample = sample.copy()
    new_sample[key] = value_fn(new_sample)
    if "item_id" not in new_sample:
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
        new_train = Map(lambda sample: add_custom_metadata_to_sample(sample, key, value_fn),dataset.train)
    if dataset.test is not None:
        new_test = Map(lambda sample: add_custom_metadata_to_sample(sample, key, value_fn),dataset.test)
    
    return TrainDatasets(metadata=dataset.metadata, train=new_train, test=new_test)





