import os
import torch
import yaml
from pathlib import Path
from omegaconf import OmegaConf
from src.arch.god_dynamight.LatentConsistentModel import god_dynamight
from src.utils.train_utils import load_pretrained_model
from src import diff_configs
from src.utils.data_utils import prepare_dataset_and_transforms

from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar
from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from src.utils import create_splitter
from src.callback import EvaluateCallback, EvalDiffusionCallback, EvalAutoregressiveDiffusionCallback
from run import test_pretrain_model, prepare_test_dataloader



def load_config(config_path="config/uncond/train_traffic.yaml"):
    # You can use OmegaConf or PyYAML here:
    cfg = OmegaConf.load(config_path)
    return cfg

def create_model(config):
    # Create the model using your configuration.
    # Assume you have a function similar to create_dynamight_model in your training code.
    # Replace this with the actual call to create your model.
    model = god_dynamight(
            **getattr(diff_configs, config["diffusion_config"]),
            freq=config["freq"],
            use_features=config["use_features"],
            use_lags=config["use_lags"],
            normalization=config["normalization"],
            context_length=config["context_length"],
            prediction_length=config["prediction_length"],
            lr=config["lr"],
            init_skip=config["init_skip"],
            num_components=config["num_components"],
            diffusion_mode=config["diffusion_mode"]
        )
    return model

def load_model(cfg):
    model = create_model(cfg)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Load pretrained weights from checkpoint.
    ckpt_path = Path(f"diffbyol/diffbyol/exchange_feat0_lags0_0_pred{cfg.prediction_length}/pretrain_epoch={cfg.load_pretrain_epochs}.ckpt")
    if ckpt_path.exists():
        model = load_pretrained_model(model, ckpt_path, device)
        print("Model loaded from checkpoint.")
    else:
        print("Checkpoint not found!")
    model.eval()
    return model, device


def load_datasets(config):

    # Use training script's dataset preparation for consistency
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(config)
    num_rolling_evals = int(len(dataset.test) / len(dataset.train))

    training_splitter = create_splitter(
        past_length=config["context_length"] + max(model.lags_seq),
        future_length=config["prediction_length"],
        mode="train",
    )

    callbacks = []

    if config["use_validation_set"]:
        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-config["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)
        val_data = val_gen.generate_instances(
            config["prediction_length"], num_rolling_evals
        )
        callbacks = [
            EvaluateCallback(
                context_length=config["context_length"],
                prediction_length=config["prediction_length"],
                sampler=config["sampler"],
                sampler_kwargs=config["sampler_params"],
                num_samples=config["num_samples"],
                model=model,
                transformation=transformation,
                test_dataset=dataset.test,
                val_dataset=val_data,
                eval_every=config["eval_every"],
            )
        ]
    else:
        transformed_data = transformation.apply(training_data, is_train=True)


    dataset_name = config["dataset"]
    log_monitor = "train_loss"
    filename = dataset_name + "-{epoch:03d}-{train_loss:.3f}"

    test_loader, model, device, save_dir=prepare_test_dataloader(config, True)
    train_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=config["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=config["num_batches_per_epoch"],
    )
    return train_loader, test_loader, transformed_data,transformation, training_data, dataset