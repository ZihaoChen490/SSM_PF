

import torch
from datasets import get_gts_dataset
from arch.god_dynamight import god_dynamight, consistency_god_dynamight

from gluonts.dataset.split import OffsetSplitter
from .train_utils import create_transforms_multifeatures,create_transforms
#from arch.tsdiff import TSDiff

import diff_configs

# def create_model(config):
#     model = TSDiff(
#         **getattr(diff_configs, config["diffusion_config"]),
#         freq=config["freq"],
#         use_features=config["use_features"],
#         use_lags=config["use_lags"],
#         normalization=config["normalization"],
#         context_length=config["context_length"],
#         prediction_length=config["prediction_length"],
#         lr=config["lr"],
#         init_skip=config["init_skip"],
#     )
#     model.to(config["device"])
#     return model


def create_dynamight_model(config):
    model = consistency_god_dynamight(
        **getattr(diff_configs, config["diffusion_config"]),
        freq=config["freq"],
        use_features=config["use_features"],
        use_lags=config["use_lags"],
        normalization=config["normalization"],
        context_length=config["context_length"],
        prediction_length=config["prediction_length"],
        lr=config["lr"],
        init_skip=config["init_skip"],
    )
    model.to(config["device"])
    return model


def prepare_dataset_and_transforms(cfg):
    torch.manual_seed(cfg.seed)
    dataset_name = cfg["dataset"]
    freq = cfg["freq"]
    context_length = cfg["context_length"]
    prediction_length = cfg["prediction_length"]
    total_length = context_length + prediction_length
    
    # 1. Load dataset
    dataset = get_gts_dataset(dataset_name)
    assert dataset.metadata.freq == freq
    assert dataset.metadata.prediction_length == prediction_length
    #cfg["max_epochs"] = 5
    # 2. Split the dataset if needed
    if cfg["setup"] == "forecasting":
        training_data = dataset.train
    elif cfg["setup"] == "missing_values":
        missing_values_splitter = OffsetSplitter(offset=-total_length)
        training_data, _ = missing_values_splitter.split(dataset.train)
    else:
        raise ValueError(f"Unknown setup {cfg['setup']}")
    model = create_dynamight_model(cfg)  
    # 3. Create transforms
    #    (You can swap out create_transforms with create_transforms_with_multi_reps if debugging your tokenization)
    # For demonstration, let's assume we do not rely on the model here:
    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=model.time_features, # or pass in if known
        prediction_length=prediction_length,
        #context_length= context_length,
    )

    # 4. Apply transforms
    transformed_data = transformation.apply(training_data, is_train=True)

    return training_data, transformed_data, dataset, model, transformation