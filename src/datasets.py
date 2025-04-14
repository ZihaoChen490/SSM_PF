# Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# or in the "license" file accompanying this file. This file is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

import logging
import os
import shutil
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

from gluonts.dataset import DatasetWriter
from gluonts.dataset.artificial import ConstantDataset
from gluonts.dataset.common import TrainDatasets, load_datasets
from gluonts.dataset.jsonl import JsonLinesWriter

from gluonts.dataset.repository._artificial import generate_artificial_dataset
from gluonts.dataset.repository._airpassengers import generate_airpassengers_dataset
from gluonts.dataset.repository._gp_copula_2019 import generate_gp_copula_dataset
from gluonts.dataset.repository._lstnet import generate_lstnet_dataset
from gluonts.dataset.repository._m3 import generate_m3_dataset
from gluonts.dataset.repository._m4 import generate_m4_dataset
from gluonts.dataset.repository._m5 import generate_m5_dataset
from gluonts.dataset.repository._tsf_datasets import generate_forecasting_dataset
from gluonts.dataset.repository._uber_tlc import generate_uber_dataset
from gluonts.dataset.common import MetaData, TrainDatasets, load_datasets

# SPDX-License-Identifier: Apache-2.0
import os
import tarfile
from pathlib import Path
from urllib import request
import json

from gluonts.dataset.common import load_datasets
from gluonts.dataset.repository.datasets import  get_download_path, JsonLinesWriter
from gluonts.dataset import DatasetWriter

from gluonts.dataset.common import Map, TrainDatasets
import pandas as pd

default_dataset_path: Path = get_download_path() / "datasets"
wiki2k_download_link: str = "https://github.com/awslabs/gluonts/raw/b89f203595183340651411a41eeb0ee60570a4d9/datasets/wiki2000_nips.tar.gz"  # noqa: E501
default_dataset_writer = JsonLinesWriter()

import pandas as pd
from typing import Optional




def get_download_path() -> Path:
    """

    Returns
    -------
    Path
        default path to download datasets or models of gluon-ts.
        The path is either $MXNET_HOME if the environment variable is defined
        or /home/username/.mxnet/gluon-ts/
    """
    mxnet_home = os.environ.get("MXNET_HOME", None)

    if mxnet_home is not None:
        return Path(mxnet_home)

    return Path.home() / "great-explosion-murder-god-dynamight" / "temp"


dataset_recipes = {
    # each recipe generates a dataset given a path
    "constant": partial(
        generate_artificial_dataset, dataset=ConstantDataset()
    ),
    "exchange_rate": partial(
        generate_lstnet_dataset, dataset_name="exchange_rate"
    ),
    "solar-energy": partial(
        generate_lstnet_dataset, dataset_name="solar-energy"
    ),
    "electricity": partial(
        generate_lstnet_dataset, dataset_name="electricity"
    ),
    "traffic": partial(generate_lstnet_dataset, dataset_name="traffic"),
    "exchange_rate_nips": partial(
        generate_gp_copula_dataset, dataset_name="exchange_rate_nips"
    ),
    "electricity_nips": partial(
        generate_gp_copula_dataset, dataset_name="electricity_nips"
    ),
    "traffic_nips": partial(
        generate_gp_copula_dataset, dataset_name="traffic_nips"
    ),
    "solar_nips": partial(
        generate_gp_copula_dataset, dataset_name="solar_nips"
    ),
    "wiki-rolling_nips": partial(
        generate_gp_copula_dataset, dataset_name="wiki-rolling_nips"
    ),
    "taxi_30min": partial(
        generate_gp_copula_dataset, dataset_name="taxi_30min"
    ),
    "kaggle_web_traffic_with_missing": partial(
        generate_forecasting_dataset,
        dataset_name="kaggle_web_traffic_with_missing",
    ),
    "kaggle_web_traffic_without_missing": partial(
        generate_forecasting_dataset,
        dataset_name="kaggle_web_traffic_without_missing",
    ),
    "kaggle_web_traffic_weekly": partial(
        generate_forecasting_dataset,
        dataset_name="kaggle_web_traffic_weekly",
    ),
    "m1_yearly": partial(
        generate_forecasting_dataset, dataset_name="m1_yearly"
    ),
    "m1_quarterly": partial(
        generate_forecasting_dataset, dataset_name="m1_quarterly"
    ),
    "m1_monthly": partial(
        generate_forecasting_dataset, dataset_name="m1_monthly"
    ),
    "nn5_daily_with_missing": partial(
        generate_forecasting_dataset, dataset_name="nn5_daily_with_missing"
    ),
    "nn5_daily_without_missing": partial(
        generate_forecasting_dataset,
        dataset_name="nn5_daily_without_missing",
    ),
    "nn5_weekly": partial(
        generate_forecasting_dataset, dataset_name="nn5_weekly"
    ),
    "tourism_monthly": partial(
        generate_forecasting_dataset, dataset_name="tourism_monthly"
    ),
    "tourism_quarterly": partial(
        generate_forecasting_dataset, dataset_name="tourism_quarterly"
    ),
    "tourism_yearly": partial(
        generate_forecasting_dataset, dataset_name="tourism_yearly"
    ),
    "cif_2016": partial(generate_forecasting_dataset, dataset_name="cif_2016"),
    "london_smart_meters_without_missing": partial(
        generate_forecasting_dataset,
        dataset_name="london_smart_meters_without_missing",
    ),
    "wind_farms_without_missing": partial(
        generate_forecasting_dataset,
        dataset_name="wind_farms_without_missing",
    ),
    "car_parts_without_missing": partial(
        generate_forecasting_dataset,
        dataset_name="car_parts_without_missing",
    ),
    "dominick": partial(generate_forecasting_dataset, dataset_name="dominick"),
    "fred_md": partial(generate_forecasting_dataset, dataset_name="fred_md"),
    "pedestrian_counts": partial(
        generate_forecasting_dataset, dataset_name="pedestrian_counts"
    ),
    "hospital": partial(generate_forecasting_dataset, dataset_name="hospital"),
    "covid_deaths": partial(
        generate_forecasting_dataset, dataset_name="covid_deaths"
    ),
    "kdd_cup_2018_without_missing": partial(
        generate_forecasting_dataset,
        dataset_name="kdd_cup_2018_without_missing",
    ),
    "weather": partial(generate_forecasting_dataset, dataset_name="weather"),
    "m3_monthly": partial(generate_m3_dataset, m3_freq="monthly"),
    "m3_quarterly": partial(generate_m3_dataset, m3_freq="quarterly"),
    "m3_yearly": partial(generate_m3_dataset, m3_freq="yearly"),
    "m3_other": partial(generate_m3_dataset, m3_freq="other"),
    "m4_hourly": partial(
        generate_m4_dataset,
        m4_freq="Hourly",
        pandas_freq="H",
        prediction_length=48,
    ),
    "m4_daily": partial(
        generate_m4_dataset,
        m4_freq="Daily",
        pandas_freq="D",
        prediction_length=14,
    ),
    "m4_weekly": partial(
        generate_m4_dataset,
        m4_freq="Weekly",
        pandas_freq="W",
        prediction_length=13,
    ),
    "m4_monthly": partial(
        generate_m4_dataset,
        m4_freq="Monthly",
        pandas_freq="M",
        prediction_length=18,
    ),
    "m4_quarterly": partial(
        generate_m4_dataset,
        m4_freq="Quarterly",
        pandas_freq="Q",
        prediction_length=8,
    ),
    "m4_yearly": partial(
        generate_m4_dataset,
        m4_freq="Yearly",
        pandas_freq="Y",
        prediction_length=6,
    ),
    "m5": partial(
        generate_m5_dataset,
        pandas_freq="D",
        prediction_length=28,
        m5_file_path=get_download_path() / "m5",
    ),
    "uber_tlc_daily": partial(
        generate_uber_dataset, uber_freq="Daily", prediction_length=7
    ),
    "uber_tlc_hourly": partial(
        generate_uber_dataset, uber_freq="Hourly", prediction_length=24
    ),
    "airpassengers": partial(generate_airpassengers_dataset),
}


dataset_names = list(dataset_recipes.keys())

default_dataset_path = get_download_path() / "datasets"


def materialize_dataset(
    dataset_name: str,
    path: Path = default_dataset_path,
    regenerate: bool = False,
    dataset_writer: DatasetWriter = default_dataset_writer,
    prediction_length: Optional[int] = None,
) -> Path:
    """
    Ensures that the dataset is materialized under the `path / dataset_name`
    path.

    Parameters
    ----------
    dataset_name
        Name of the dataset, for instance "m4_hourly".
    regenerate
        Whether to regenerate the dataset even if a local file is present.
        If this flag is False and the file is present, the dataset will not
        be downloaded again.
    path
        Where the dataset should be saved.
    prediction_length
        The prediction length to be used for the dataset. If None, the default
        prediction length will be used. The prediction length might not be
        available for all datasets.

    Returns
    -------
        The path where the dataset is materialized
    """
    assert dataset_name in dataset_recipes.keys(), (
        f"{dataset_name} is not present, please choose one from "
        f"{sorted(dataset_recipes)}."
    )

    path.mkdir(parents=True, exist_ok=True)
    dataset_path = path / dataset_name

    dataset_recipe = dataset_recipes[dataset_name]

    if not dataset_path.exists() or regenerate:
        logging.info(f"downloading and processing {dataset_name}")
        if dataset_path.exists():
            # If regenerating, we need to remove the directory contents
            shutil.rmtree(dataset_path)
            dataset_path.mkdir()

        # Optionally pass prediction length to not override any non-None
        # defaults (e.g. for M4)
        kwargs: Dict[str, Any] = {"dataset_path": dataset_path}
        if prediction_length is not None:
            kwargs["prediction_length"] = prediction_length
        kwargs["dataset_writer"] = dataset_writer
        dataset_recipe(**kwargs)
    else:
        logging.info(
            f"using dataset already processed in path {dataset_path}."
        )

    return dataset_path


def get_dataset(
    dataset_name: str,
    path: Path = default_dataset_path,
    regenerate: bool = False,
    dataset_writer: DatasetWriter = default_dataset_writer,
    prediction_length: Optional[int] = None,
) -> TrainDatasets:
    """
    Get a repository dataset.

    The datasets that can be obtained through this function have been used
    with different processing over time by several papers (e.g., [SFG17]_,
    [LCY+18]_, and [YRD15]_) or are obtained through the `Monash Time Series
    Forecasting Repository <https://forecastingdata.org/>`_.

    Parameters
    ----------
    dataset_name
        Name of the dataset, for instance "m4_hourly".
    regenerate
        Whether to regenerate the dataset even if a local file is present.
        If this flag is False and the file is present, the dataset will not
        be downloaded again.
    path
        Where the dataset should be saved.
    prediction_length
        The prediction length to be used for the dataset. If None, the default
        prediction length will be used. If the dataset is already materialized,
        setting this option to a different value does not have an effect.
        Make sure to set `regenerate=True` in this case. Note that some
        datasets from the Monash Time Series Forecasting Repository do not
        actually have a default prediction length -- the default then depends
        on the frequency of the data:
        - Minutely data --> prediction length of 60 (one hour)
        - Hourly data --> prediction length of 48 (two days)
        - Daily data --> prediction length of 30 (one month)
        - Weekly data --> prediction length of 8 (two months)
        - Monthly data --> prediction length of 12 (one year)
        - Yearly data --> prediction length of 4 (four years)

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

def get_ETT_datasets(
    dataset_name: str,
    prediction_length: int,
    csv_path: Path = None,
    regenerate: bool = False,
):
    """
    Load an ETT dataset (e.g., 'ETTh1', 'ETTh2', 'ETTm1', or 'ETTm2')
    from a local CSV file and return a GluonTS TrainDatasets object.

    Parameters
    ----------
    dataset_name : str
        The name of the dataset (e.g., 'ETTh1').
    prediction_length : int
        The prediction horizon (e.g., 48 for hourly data).
    csv_path : Path, optional
        The path to the CSV file. If not provided, it defaults to
        default_dataset_path / dataset_name / f"{dataset_name}.csv".
    regenerate : bool, default False
        If True, forces reprocessing even if the dataset is already materialized.

    Returns
    -------
    ds : TrainDatasets
        The loaded GluonTS dataset, containing train and test partitions.
    """
    # Set up the dataset directory
    dataset_dir = default_dataset_path / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Determine the CSV file path if not provided.
    if csv_path is None:
        csv_path = dataset_dir / f"{dataset_name}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found at {csv_path}")

    # Load CSV data using pandas
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])

    # Here we assume the second column contains the target values.
    # Adjust target_col if your CSV layout differs.
    target_col = df.columns[1]
    target = df[target_col].tolist()

    # Get the start timestamp from the first date in the CSV.
    start = df["date"].iloc[0].strftime("%Y-%m-%d %H:%M:%S")

    # Split the data into training and test parts (e.g., 80/20 split)
    split_idx = int(len(target) * 0.8)
    train_target = target[:split_idx]
    # For the test partition, include prediction_length values from the end of train as context.
    test_target = target[split_idx - prediction_length:]

    # Create sample dictionaries for train and test partitions.
    train_sample = {
        "target": train_target,
        "start": start,
        "item_id": f"{dataset_name}_train",
    }
    test_sample = {
        "target": test_target,
        "start": start,
        "item_id": f"{dataset_name}_test",
    }

    # Create the metadata object.
    # Here we assume hourly frequency ('H') – adjust if needed.
    meta = MetaData(cardinality=1, freq="H", prediction_length=prediction_length)

    # Create the TrainDatasets object.
    ds = TrainDatasets(metadata=meta, train=[train_sample], test=[test_sample])

    # Materialize the processed dataset on disk if needed.
    # We check if the "train" partition exists in the dataset directory.
    if regenerate or not (dataset_dir / "train").exists():
        ds.save(path_str=str(dataset_dir), writer=default_dataset_writer, overwrite=True)

    # Reload and return the dataset using the standard GluonTS loader.
    ds = load_datasets(
        metadata=dataset_dir,
        train=dataset_dir / "train",
        test=dataset_dir / "test",
    )
    return ds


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
    print('default_dataset_path:',default_dataset_path)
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


import os
from pathlib import Path
import tarfile
from urllib import request

def get_gts_dataset(dataset_name, prediction_length):
    # Define the path for the dataset
    wiki_dataset_path = default_dataset_path / dataset_name
    Path(default_dataset_path).mkdir(parents=True, exist_ok=True)

    def dataset_exists_and_correct_length(dataset_path, prediction_length):
        # Check if dataset exists and has correct structure
        if not dataset_path.exists():
            return False
            
        # Check if metadata file exists
        metadata_path = dataset_path / "metadata.json"
        if not metadata_path.exists():
            return False
            
        # Check if train and test directories exist
        train_path = dataset_path / "train"
        test_path = dataset_path / "test"
        if not (train_path.exists() and test_path.exists()):
            return False
            
        # Load metadata to check prediction length
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                if metadata.get('prediction_length') != prediction_length:
                    print(f"Prediction length mismatch: expected {prediction_length}, got {metadata.get('prediction_length')}")
                    return False
        except Exception as e:
            print(f"Error reading metadata: {e}")
            return False
            
        return True

    # Load or generate dataset based on existence and structure
    if dataset_name == "wiki2000_nips":
        if not dataset_exists_and_correct_length(wiki_dataset_path, prediction_length):
            if not wiki_dataset_path.exists():
                tar_file_path = wiki_dataset_path.parent / f"{dataset_name}.tar.gz"
                request.urlretrieve(wiki2k_download_link, tar_file_path)
                with tarfile.open(tar_file_path) as tar:
                    tar.extractall(path=wiki_dataset_path.parent)
                os.remove(tar_file_path)
            # Load dataset after extraction
            ds = load_datasets(
                metadata=wiki_dataset_path / "metadata",
                train=wiki_dataset_path / "train",
                test=wiki_dataset_path / "test",
            )
        else:
            print(f"{dataset_name} dataset already exists with correct structure and prediction length.")
            ds = load_datasets(
                metadata=wiki_dataset_path / "metadata",
                train=wiki_dataset_path / "train",
                test=wiki_dataset_path / "test",
            )
    elif dataset_name in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]:
        if not dataset_exists_and_correct_length(wiki_dataset_path, prediction_length):
            ds = get_ETT_datasets(dataset_name, prediction_length=prediction_length, regenerate=True)
        else:
            print(f"{dataset_name} dataset already exists with correct structure and prediction length.")
            ds = get_ETT_datasets(dataset_name, prediction_length=prediction_length, regenerate=False)
    else:
        if not dataset_exists_and_correct_length(wiki_dataset_path, prediction_length):
            ds = get_dataset(dataset_name, prediction_length=prediction_length, regenerate=True)
        else:
            print(f"{dataset_name} dataset already exists with correct structure and prediction length.")
            ds = get_dataset(dataset_name, prediction_length=prediction_length, regenerate=False)

    # Verify dataset separation
    train_samples = list(ds.train)
    test_samples = list(ds.test)
    print(f"Train samples: {len(train_samples)}, Test samples: {len(test_samples)}")
    
    # Add global start index to metadata
    ds = inject_custom_metadata(ds, key="global_start_idx", value_fn=timestamp_to_index)
    print_dataset_properties(ds)

    return ds

def print_dataset_properties(ds):
    print("===== Dataset Properties =====")
    # Print the metadata information
    if hasattr(ds, "metadata"):
        print("Metadata:")
        try:
            # If ds.metadata is an object with __dict__
            for key, value in vars(ds.metadata).items():
                print(f"  {key}: {value}")
        except Exception:
            print(ds.metadata)
    else:
        print("No metadata attribute found.")

    # List training samples and their keys
    if hasattr(ds, "train"):
        train_samples = list(ds.train)
        print(f"Train samples: {len(train_samples)}")
        if len(train_samples) > 0:
            print("Keys of the first train sample:")
            for key in train_samples[0].keys():
                try:
                    print(f"  {key}",len(train_samples[0][key]),train_samples[0][key])
                except Exception as e:
                    print(f"  {key}: Error - {e}",train_samples[0][key])
    else:
        print("No train attribute found.")

    # List testing samples and their keys
    if hasattr(ds, "test"):
        test_samples = list(ds.test)
        print(f"Test samples: {len(test_samples)}")
        if len(test_samples) > 0:
            print("Keys of the first test sample:")
            for key in test_samples[0].keys():
                try:
                    print(f"  {key}",len(test_samples[0][key]),test_samples[0][key])
                except Exception as e:
                    print(f"  {key}: Error - {e}",test_samples[0][key])
    else:
        print("No test attribute found.")
    print("================================")

def get_ETT_datasets(
    dataset_name: str,
    prediction_length: int,
    csv_path: Path = None,
    regenerate: bool = False,
) -> TrainDatasets:
    """
    Load an ETTh dataset (e.g., 'ETTh1' or 'ETTh2') from a local CSV file and return
    a GluonTS TrainDatasets object using fixed boundaries.

    For ETTh datasets, the splitting boundaries are defined as:
      - Train sample: data[0 : 12*30*24] (i.e. first 8640 data points)
      - Test sample: data[(12*30*24 - prediction_length) : (12*30*24 + 4*30*24)]
        (i.e. from 8640 - prediction_length to 8640 + 2880 = 11520)

    Parameters
    ----------
    dataset_name : str
        The name of the dataset (e.g., 'ETTh1').
    prediction_length : int
        The prediction horizon.
    csv_path : Path, optional
        The path to the CSV file. If not provided, it defaults to:
        default_dataset_path / dataset_name / f"{dataset_name}.csv"
    regenerate : bool, default False
        If True, forces reprocessing of the CSV file even if the dataset is already materialized.

    Returns
    -------
    ds : TrainDatasets
        The loaded GluonTS dataset.
    """
    dataset_dir = default_dataset_path / dataset_name
    data_dir = default_dataset_path / "ETT-small"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Use the provided CSV file path or the default one inside the dataset directory.
    if csv_path is None:
        csv_path = data_dir / f"{dataset_name}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found at {csv_path}")

    metadata_file = dataset_dir / "metadata.json"

    # If regeneration is requested or the dataset has not been materialized yet, process the CSV.
    if regenerate or not metadata_file.exists():
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Read and parse CSV.
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])

        # Assume that the first column is the date and the second column is the target.
        target_col = df.columns[1]
        target = df[target_col].tolist()

        # Use the first timestamp as the start of the series.
        start = df["date"].iloc[0].strftime("%Y-%m-%d %H:%M:%S")

        # Define fixed boundaries for ETTh datasets.
        T_train = 12 * 30 * 24          # 8640 data points (approx. one year)
        T_test_end = 12 * 30 * 24 + 4 * 30 * 24  # 8640 + 2880 = 11520 data points

        # Create training and testing targets.
        train_target = target[:T_train]
        test_target = target[T_train - prediction_length:T_test_end]

        # Build the GluonTS samples.
        train_sample = {
            "target": train_target,
            "start": start,
            "item_id": f"{dataset_name}_train",
        }
        test_sample = {
            "target": test_target,
            "start": start,
            "item_id": f"{dataset_name}_test",
        }

        # For ETTh datasets, we assume hourly frequency.
        freq = "H"
        meta = MetaData(cardinality=1, freq=freq, prediction_length=prediction_length)
        ds = TrainDatasets(metadata=meta, train=[train_sample], test=[test_sample])

        # Materialize the dataset (this will create metadata.json, and train/ and test/ partitions).
        ds.save(path_str=str(dataset_dir), writer=default_dataset_writer, overwrite=True)

    # Load and return the dataset.
    ds = load_datasets(
        metadata=dataset_dir,
        train=dataset_dir / "train",
        test=dataset_dir / "test",
    )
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

