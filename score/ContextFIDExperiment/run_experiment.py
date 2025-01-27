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
from datetime import datetime
from pathlib import Path
from random import choice
import argparse

import pandas as pd
import torch
import yaml
import os
import sys
print(sys.path)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from cnn_encoder import CausalCNNEncoder  # Replace with your encoder if different
from helpers import look_for_model
from experimental_setup_refactored import Experiment
from res2tex import toLatex

from utils.create_model import create_dynamight_model
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s %(message)s",
    datefmt="[%Y-%m-%d %H:%M:%S]",
)
logger = logging.getLogger(__name__)


def main(
    embed_dir: str,
    ldm_model_path: str,
    csv_path_save_result: Path = None,
    csv_path_experiment: Path = None,
    nb_run_experiment: int = 10,
    save_location: Path = Path.cwd(),
    training_job_name: str = None,
):

    # data_model = yaml.load(
    #     open(Path(ldm_model_path) / "data.yml"), Loader=yaml.FullLoader
    # )
    #TrainingJobName = data_model["TrainingJobName"]
    df_experiment = pd.read_csv(csv_path_experiment,skipinitialspace=True,)
    print("Columns in ExperimentFollowUp.csv:", df_experiment.columns.tolist())
    filtered_jobs = df_experiment[df_experiment["TrainingJobName"] == "electricity_ud8"]
    print(filtered_jobs)

    _, di = (
        df_experiment[df_experiment["TrainingJobName"] == training_job_name]
        .to_dict(orient="index")
        .popitem()
    )
    embed_dir = Path(embed_dir) #/ data_model["dataset"]
    print('embed_dir:', embed_dir)
    embed_model_path =   list(embed_dir.glob("diff_*"))
    print('embed_model_path:', embed_model_path)
    embede_config_path = "config/uncond/train_electricity.yaml"
    with open(embede_config_path, 'r') as file:
        cfg = yaml.safe_load(file)
    #embed_config_path = list(embed_dir.glob("configuration.txt"))[0]
    #print('embed_config_path is:', embed_config_path)
    #latex_obj = toLatex(path_to_config_file_CNN=embed_config_path)

    # embedder = CausalCNNEncoder(
    #     in_channels=latex_obj._get_in_channels_CNN(),
    #     channels=latex_obj._get_channels_CNN(),
    #     depth=latex_obj._get_depth_CNN(),
    #     reduced_size=latex_obj._get_reduced_size_CNN(),
    #     out_channels=latex_obj._get_out_channels_CNN(),
    #     kernel_size=latex_obj._get_kernel_size_CNN(),
    # )
    embedder =  create_dynamight_model(cfg)  
    
    print("HELLO", embed_model_path)
    embedder.load_state_dict(
        torch.load(str(embed_model_path[0]), map_location=torch.device("cpu"))
    )
    embedder.eval()

    exp = Experiment(
        config_path=embede_config_path,
        model_similarity_score=embedder,
        model=embedder,
    )
    fid_ts, fid_embed = exp.run_FID(nb_run_experiment)

    di["FID_MEAN"] = torch.mean(fid_embed).item()
    di["FID_STD"] = torch.std(fid_embed).item()
    di["FID_TS_MEAN"] = torch.mean(fid_ts).item()
    di["FID_TS_STD"] = torch.std(fid_ts).item()
    di["nb_run_experiment"] = nb_run_experiment
    if csv_path_save_result is not None:
        df = pd.read_csv(csv_path_save_result)
        existing_id = list(df["ID_EXPERIMENT"])
        now = datetime.now()
        now_id = now.strftime("%d_%m_%Y__%H_%M_%S")
        random_id = choice(
            [ele for ele in range(0, 10000000) if ele not in existing_id]
        )
        di["ID_EXPERIMENT"] = f"{now_id}___{random_id}"
        df = df.append(di, ignore_index=True)
        df.to_csv(csv_path_save_result, index=False)


# df_train = pd.read_csv(
#     "./gluonts/model/suntheticTransformer/TrainingFollowUp.csv"
# )
# df_exp = pd.read_csv(
#     "./gluonts/model/suntheticTransformer/ExperimentFollowUp.csv"
# )

# df_unexperimented = df_train[
#     ~df_train.TrainingJobName.isin(df_exp.TrainingJobName)
# ]
# d = df_unexperimented[
#     (df_unexperimented["target_len"].isin([16, 32, 64, 128, 256]))
#     # &(df_unexperimented["cold_start_value"].isin([0., None]))
#     # &(df_unexperimented["missing_values_stretch"].isin([0., None]))
#     & (df_unexperimented["DownloadStatus"].isin([True]))
#     & (df_unexperimented["TrainingJobStatus"] == "Completed")
# ]

# di = {"TrainingJobName": list(d["TrainingJobName"])}

# list_models = look_for_model(
#     Path(
#         "path_prefix/home/ec2-user/SageMaker/gluon-ts-gan/src/gluonts/model/syntheticTransformer/TrainingFollowUp.csv"
#     ),
#     Path("/home/ec2-user/SageMaker/UnzipTrainedModels"),
#     di,
# )
# logger.info(f"Here is the list of models to run : {list_models}")
# answer = input(
#     f"You are going to run {len(list_models)} experiments, are you sure ? (yes or no): "
# )
# if answer == "yes":
#     # pass
#     for model_path in list_models:
#         main(
#             embed_dir="/home/ec2-user/SageMaker/gluon-ts-gan/src/gluonts/model/syntheticTransformer/CNN_embedder",
#             csv_path_save_result="/home/ec2-user/SageMaker/gluon-ts-gan/src/gluonts/model/syntheticTransformer/ExperimentFollowUp.csv",
#             csv_path_experiment="/home/ec2-user/SageMaker/gluon-ts-gan/src/gluonts/model/syntheticTransformer/TrainingFollowUp.csv",
#             gan_model_path=model_path,
#             nb_run_experiment=10,
#         )
# else:
#     print("Ok, not running experiments.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FID Experiments for LDM")

    parser.add_argument(
        "--embed_dir",
        type=str,
        required=True,
        help="Path to the embedding directory.",
    )
    parser.add_argument(
        "--ldm_model_path",
        type=str,
        required=True,
        help="Path to the LDM model directory containing data.yml and model checkpoint.",
    )
    parser.add_argument(
        "--csv_path_save_result",
        type=str,
        required=True,
        help="Path to save the experiment results CSV.",
    )
    parser.add_argument(
        "--csv_path_experiment",
        type=str,
        required=True,
        help="Path to the CSV file tracking trained models.",
    )
    parser.add_argument(
        "--nb_run_experiment",
        type=int,
        default=10,
        help="Number of FID runs to perform.",
    )
    parser.add_argument(
        "--save_location",
        type=str,
        default=str(Path.cwd()),
        help="Directory to save generated data.",
    )
    parser.add_argument(
        "--training_job_name",
        type=str,
        default=str(Path.cwd()),
        help="Directory to save generated data.",
    )


    args = parser.parse_args()
    main(embed_dir=args.embed_dir,
        ldm_model_path=args.ldm_model_path,
        csv_path_save_result=Path(args.csv_path_save_result),
        csv_path_experiment=Path(args.csv_path_experiment),
        nb_run_experiment=args.nb_run_experiment,
        save_location=Path(args.save_location),
        training_job_name=args.training_job_name,
    )