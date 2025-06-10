import os
import torch
import yaml
from pathlib import Path
from omegaconf import OmegaConf
from src.arch.god_dynamight import god_dynamight
from src.utils.train_utils import load_pretrained_model
from src import diff_configs
from src.utils.data_utils import prepare_dataset_and_transforms

from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar
from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from src.utils.train_utils import create_splitter
from src.utils.data_utils import prepare_test_dataloader
from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from src.arch.exp_dynamight import ExpDynamight

def load_config(config_path="config/uncond/train_traffic.yaml"):
    # You can use OmegaConf or PyYAML here:
    cfg = OmegaConf.load(config_path)
    return cfg

def create_model(config):
    # Create the model using your configuration.
    precision_map = {
            "float32": 32,     # plain fp32
            "float64": 64,     # full fp64
            "mixed16": 16,     # AMP fp16
        }
    precision_mode = config.train.precision_mode
    if config.device_config.use_gpu and config.device_config.gpu_type == 'cuda':
        devices = config.device_config.devices
        os.environ["CUDA_VISIBLE_DEVICES"] = devices
        if config.device_config.use_multi_gpu:              
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            device = torch.device(f'cuda:{local_rank}')
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(config.device_config.gpu)
            device = torch.device('cuda:{}'.format(config.device_config.gpu))
        print('Use GPU: {}'.format(device))
    elif config.device_config.use_gpu and config.device_config.gpu_type == 'mps':
        device = torch.device('mps')
        print('Use GPU: mps')
    else:
        device = torch.device('cpu')
        print('Use CPU')
    base = getattr(diff_configs, config.diffusion_config).copy()
    bp = base["backbone_parameters"].copy()
    bp.update({
        "input_dim":  config.model.params.enc_in,
        "output_dim": config.model.params.c_out,
    })
    base["backbone_parameters"] = bp
    common = dict(
        **base,
        freq               = config.data.freq,
        context_length     = config.data.context_length,
        prediction_length  = config.data.prediction_length,
        lr                 = config.train.learning_rate,
        init_skip          = config.model.params.init_skip,
        num_components     = config.model.params.num_components,
        num_channels       = config.num_channels,
        diffusion_mode     = config.model.params.diffusion_mode,
        encoder_type       = config.model.encoder_type,
        encoder_kwargs     = config.model.encoder_kwargs,
        use_features       = config.model.params.use_features,
        normalization      = config.model.params.normalization,
    )
    if config.model in ("god_dynamight", "unconditional"):
        ModelClass = god_dynamight
        extras = dict(
            model_type = "god_dynamight",
            use_lags   = config.model.params.use_lags,
        )
    else:
        ModelClass = ExpDynamight
        extras = dict(
            model_type   = "exp_dynamight",
            num_features = config.num_features,
            use_lags     = False,
            task_feat    = config.data.features,
            use_warmup_padding= config.model.params.use_warmup_padding,
            warmup_padding_epochs=config.model.params.warmup_padding_epochs,

        )
    # 5) instantiate and send to device
    model = ModelClass(**common, **extras).to(device)
    model.save_dir = Path.cwd() / config.log_dir            
    return  model.double() if precision_mode == "float64" else model.float(), device

def load_model(cfg,ckpt_path=None):
    model,device = create_model(cfg)    
    # Load pretrained weights from checkpoint.
    ckpt_args = dict(
        model_type="exp_dynamight",
        diffusion_mode=cfg.model.params.diffusion_mode,
        prediction_length=cfg.data.prediction_length,
        context_length=cfg.data.context_length,
        encoder_type=cfg.model.encoder_type,
        num_components=cfg.model.params.num_components,
        strict=False,
    )

    model = model.load_from_checkpoint(str(ckpt_path), **ckpt_args)
    model = model.to(device)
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

    if config["use_validation_set"]:
        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-config["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)
        val_data = val_gen.generate_instances(
            config["prediction_length"], num_rolling_evals
        )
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