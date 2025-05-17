# -*-Encoding: utf-8 -*-
"""
Description:
    If you use any part of the code in this repository, please consider citing the following paper:
    Yan Li et al. Generative Time Series Forecasting with Diffusion, Denoise, and Disentanglement,
    in Proceedings of 36th Conference on Neural Information Processing Systems (NeurIPS '22),
    November 28 -- December 9, 2022.
Authors:
    Li,Yan (liyan22021121@gmail.com)
"""

import argparse
import logging
import os
import random

import numpy as np

from exp.exp_model import Exp_Model


def setup_logger(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

fix_seed = 1
random.seed(fix_seed)
import torch

torch.set_float32_matmul_precision("high")
np.random.seed(fix_seed)

parser = argparse.ArgumentParser(description="generating")

parser.add_argument(
    "--root_path", type=str, default="./data/", help="root path of the data file"
)
parser.add_argument(
    "--data_path", type=str, default="electricity.csv", help="data file"
)  # change it accordingly
parser.add_argument(
    "--target", type=str, default="OT", help="target variable in S or MS task"
)
parser.add_argument(
    "--features",
    type=str,
    default="MS",
    help="forecasting task, options: [M, S, MS]; "
    "M: multivariate predict multivariate, "
    "S: univariate predict univariate, "
    "MS: multivariate predict univariate",
)
parser.add_argument(
    "--freq",
    type=str,
    default="h",
    help="frequency for time features encoding, "
    "options: [s -- second, t -- minutely, h -- hourly, "
    "d -- daily, b -- business days, w -- week, m -- month], "
    "you can also use more detailed frequency like 15min or 3h",
)
parser.add_argument(
    "--checkpoints",
    type=str,
    default="./temp/D3VAE/checkpoints/",
    help="location of model checkpoints",
)
parser.add_argument(
    "--arch_instance", type=str, default="res_mbconv", help="the architecture type"
)

# load data
parser.add_argument(
    "--sequence_length", type=int, default=16, help="input sequence length"
)
parser.add_argument(
    "--prediction_length", type=int, default=16, help="prediction sequence length"
)
parser.add_argument(
    "--percentage",
    type=float,
    default=0.05,
    help="the used percentage of the whole dataset",
)
parser.add_argument("--target_dim", type=int, default=1, help="dimension of target")
parser.add_argument("--input_dim", type=int, default=321, help="dimension of input")
parser.add_argument(
    "--hidden_size", type=int, default=128, help="dimension of the hidden sstates"
)
parser.add_argument(
    "--embedding_dimension", type=int, default=64, help="feature embedding dimension"
)
parser.add_argument(
    "--gpu_type", type=str, default="cuda", help="gpu type"
)  # cuda or mps

# diffusion process
parser.add_argument(
    "--diff_steps", type=int, default=100, help="number of the diff step"
)
parser.add_argument("--dropout_rate", type=float, default=0.1, help="dropout rate")
parser.add_argument(
    "--beta_schedule", type=str, default="linear", help="the type of beta schedule"
)
parser.add_argument(
    "--beta_start", type=float, default=0.0, help="start of the beta schedule"
)
parser.add_argument(
    "--beta_end", type=float, default=0.01, help="end of the beta schedule"
)
parser.add_argument(
    "--scale", type=float, default=0.1, help="set smaller diffusion scale for target"
)

parser.add_argument("--psi", type=float, default=0.5, help="trade off parameter psi")
parser.add_argument(
    "--lambda1", type=float, default=1, help="trade off parameter lambda"
)
parser.add_argument(
    "--gamma", type=float, default=0.01, help="trade off parameter gamma"
)

# Bidirectional VAE
parser.add_argument("--mult", type=float, default=1, help="mult of channels")
parser.add_argument("--num_layers", type=int, default=2, help="num of RNN layers")
parser.add_argument(
    "--num_channels_enc",
    type=int,
    default=32,
    help="initinal number of channels in encoder",
)
parser.add_argument(
    "--channel_mult", type=int, default=2, help="multiplier of the channels"
)
parser.add_argument(
    "--num_preprocess_blocks",
    type=int,
    default=1,
    help="number of preprocessing blocks",
)
parser.add_argument(
    "--num_preprocess_cells", type=int, default=3, help="number of cells per block"
)
parser.add_argument("--groups_per_scale", type=int, default=2, help="number of groups")
parser.add_argument(
    "--num_postprocess_blocks",
    type=int,
    default=1,
    help="number of postprocessing blocks",
)
parser.add_argument(
    "--num_postprocess_cells", type=int, default=2, help="number of cells per block"
)
parser.add_argument(
    "--num_channels_dec", type=int, default=32, help="number of channels in decoder"
)
parser.add_argument(
    "--num_latent_per_group",
    type=int,
    default=8,
    help="number of channels in latent variables per group",
)

# training settings
parser.add_argument(
    "--num_workers", type=int, default=0, help="data loader num workers"
)
parser.add_argument("--patience", type=int, default=5, help="data loader num workers")
parser.add_argument("--itr", type=int, default=5, help="experiments times")
parser.add_argument("--dim", type=int, default=-1, help="forecasting dims")
parser.add_argument("--train_epochs", type=int, default=20, help="train epochs")
parser.add_argument(
    "--batch_size", type=int, default=16, help="batch size of train input data"
)
parser.add_argument(
    "--learning_rate", type=float, default=0.005, help="optimizer learning rate"
)
parser.add_argument("--weight_decay", type=float, default=0.00, help="weight decay")
parser.add_argument("--loss_type", type=str, default="kl", help="loss function")
parser.add_argument(
    "--inverse", type=bool, default=False, help="whether inverse the output"
)
parser.add_argument(
    "--augmentation_ratio", type=int, default=0, help="How many times to augment"
)

# device
parser.add_argument("--use_gpu", type=bool, default=True, help="use gpu")
parser.add_argument("--gpu", type=int, default=0, help="gpu")
parser.add_argument(
    "--use_multi_gpu", action="store_true", help="use multiple gpus", default=False
)
parser.add_argument(
    "--devices", type=str, default="0,1,2,3", help="device ids of multiple gpus"
)

parser.add_argument(
    "--log_dir", type=str, default="./temp/D3VAE/logs/", help="location of log"
)

args = parser.parse_args()

setup_logger(args.log_dir)


args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(" ", "")
    device_ids = args.devices.split(",")
    args.device_ids = [int(id_) for id_ in device_ids]
    print()
    print(f"Use GPU: {args.device_ids}, total {len(args.device_ids)} GPUs for training")
    print()
    args.gpu = args.device_ids[0]
args.detail_freq = args.freq
args.freq = args.freq[-1:]

logger.info("Args in experiment:")
logger.info(args)

Exp = Exp_Model
all_mse = []
all_mae = []
for ii in range(args.itr):
    setting = f"{args.data_path}_sl_{args.sequence_length}_pl{args.prediction_length}_{ii}_dim{args.dim}_scale{args.scale}_diffsteps{args.diff_steps}_itr{ii}"
    exp = Exp(args)  # set experiments
    logger.info(f">>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>")
    exp.train(setting)
    logger.info(f">>>>>>>start testing : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>")
    mae, mse = exp.test(setting)
    all_mae.append(mae)
    all_mse.append(mse)
    torch.cuda.empty_cache()

logger.info(
    f"Final performance, mean MAE: {np.mean(np.array(all_mae))}, mean MSE: {np.mean(np.array(all_mse))}"
)
logger.info(
    f"Final performance, std MAE: {np.std(np.array(all_mae))}, std MSE: {np.std(np.array(all_mse))}"
)
