import torch
from pathlib import Path

from src import diff_configs
from great_explosion_murder_god_dynamight.temp.z_old_temp.god_dynamight import god_dynamight
from src.utils.train_utils import create_transforms_multifeatures,create_transforms
from src.data.data_factory import data_provider
from src.data.datasets import get_gts_dataset, timestamp_to_index, get_gts_dataset_csv

import numpy as np
import pandas as pd

from torch.utils.data import DataLoader
from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from src.arch.exp_dynamight import ExpDynamight
from src.data.gift_eval_loader import load_gift_eval_datasets
from gluonts.dataset.common import TrainDatasets


def prepare_train_dataloader(cfg, mode: str = "pretrain"):
    """
    Return a training DataLoader for:
      - god_dynamight  × {pretrain, diffusion, finetune}  → a GluonTS TrainDataLoader
      - exp_dynamight  × {pretrain, diffusion, finetune}  → an Exp_Long_Term_Forecast dataloader
    
    Usage:
        train_loader = prepare_train_dataloader(cfg, mode="pretrain")
    """
    # 1) build raw + transformed data, plus the split-transformer
    
    # 2) for GluonTS branch:
    if cfg.model.type == "god_dynamight":
        from gluonts.dataset.split import OffsetSplitter
        from gluonts.dataset.loader import InferenceDataLoader, TrainDataLoader
        from gluonts.dataset.common import Cached
        from gluonts.torch.batchify import batchify
        from src.utils.train_utils import create_splitter
        # ----- new Gift‑Eval branch -----
        if cfg.data.dataset == "gift_eval":
            # 1) load the two ListDatasets
            td = load_gift_eval_datasets(cfg.data.root_path)
            # 2) hand off to your existing GluonTS loader factory
            from src.data.loaders import make_gluon_loaders_from_train_test  # see note below
            train_dl, val_dl = make_gluon_loaders_from_train_test(
                td.train, td.test, cfg
            )
            return train_dl, val_dl

        training_data, transformed_data, dataset, model_obj, transformation = prepare_dataset_and_transforms(cfg)
        # use same splitter for all three train-modes (pretrain, diffusion, finetune)
        splitter = create_splitter(
            past_length = cfg.data.context_length + max(model_obj.lags_seq),
            future_length = cfg.data.prediction_length,
            mode = "train"   # GluonTS only needs 'train' for fitting
        )
        train_loader = TrainDataLoader(
            dataset           = Cached(transformed_data),
            batch_size        = cfg.data.batch_size,
            stack_fn          = batchify,
            transform         = splitter,
            num_batches_per_epoch = cfg.data.num_batches_per_epoch
        )

        if cfg.train.use_validation_set:
            num_rolling_evals = int(len(dataset.test) / len(dataset.train))
            transformed_data = transformation.apply(training_data, is_train=True)
            train_val_splitter = OffsetSplitter(
                offset=-cfg.data["prediction_length"] * num_rolling_evals
            )
            _, val_gen = train_val_splitter.split(training_data)
            val_data = val_gen.generate_instances(
                cfg.data["prediction_length"], num_rolling_evals
            )
            return train_loader, val_data
        else:
            return train_loader
    # 3) for Exp branch:
    elif cfg.model.type == "exp_dynamight":
        # instantiate your Exp experiment (it builds its own internal loaders)
        exp = Exp_Long_Term_Forecast(cfg)
        # pick the right one:
        if mode == "pretrain":
            return exp.train_loader_pretrain   # assume you attach these attrs in Exp
        elif mode == "diffusion":
            return exp.train_loader_diffusion
        elif mode == "finetune":
            return exp.train_loader_finetune
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    else:
        raise ValueError(f"Unsupported model.type: {cfg.model.type}")

def create_dynamight_model(config):
    # 统一获取prediction_length和context_length
    context_length = config.data.context_length
    prediction_length = config.data.prediction_length

    # 根据配置选择模型类型
    if config.model.type == "exp_dynamight":

        model = ExpDynamight(
            **getattr(diff_configs, config["diffusion_config"]),
            freq=config.data.freq,
            use_features=config.model.params.use_features,
            use_lags=config.model.params.use_lags,
            normalization=config.model.params.normalization,
            context_length=context_length,
            prediction_length=prediction_length,
            lr=config.optimizer.lr,
            init_skip=config.model.params.init_skip,
            num_components=config.model.params.num_components,
            diffusion_mode=config.model.params.diffusion_mode,
            model_type="exp_dynamight",
        )
        print('diffusion_mode:',config.model.params.diffusion_mode)
    else:
        # GluonTS模式：使用原有的god_dynamight
        model = god_dynamight(
            **getattr(diff_configs, config["diffusion_config"]),
            freq=config.data.freq,
            use_features=config.model.params.use_features,
            use_lags=config.model.params.use_lags,
            normalization=config.model.params.normalization,
            context_length=context_length,
            prediction_length=prediction_length,
            lr=config.optimizer.lr,
            model_type="glunots",
            init_skip=config.model.params.init_skip,
            num_components=config.model.params.num_components,
            diffusion_mode=config.model.params.diffusion_mode
        )
    
    model.to(config.device_config.device)
    return model



def prepare_dataset_and_transforms(cfg):
    """准备数据集和转换"""
    torch.manual_seed(cfg.seed)
    
    dataset_name = cfg.data.get("dataset", "traffic") 
    freq = cfg.data.get("freq", "H")  
    
    context_length = cfg.data.context_length
    prediction_length = cfg.data.prediction_length
        
    print('context_length:',context_length,'prediction_length:',prediction_length)
    window_length = context_length + prediction_length
    model_type = cfg.model.type.lower()
    if model_type == "exp_dynamight":
        train_data, train_loader = data_provider(cfg, 'train')
        val_data, val_loader = data_provider(cfg, 'val')
        test_data, test_loader = data_provider(cfg, 'test')
        
        model = create_dynamight_model(cfg)
        
        # 创建transforms
        transformation = create_transforms(
            num_feat_dynamic_real=0,
            num_feat_static_cat=0,
            num_feat_static_real=0,
            time_features=model.time_features,
            prediction_length=prediction_length,
        )
        
        transformed_data = transformation.apply(train_data, is_train=True)
        
        return train_data, transformed_data, test_data, model, transformation
        
    else:
        from gluonts.dataset.split import OffsetSplitter
        dataset = get_gts_dataset(dataset_name, prediction_length=prediction_length)
        print('dataset.metadata.freq:',dataset.metadata.freq)
        print('freq',freq)
        assert dataset.metadata.freq.lower() == freq.lower()
        assert dataset.metadata.prediction_length == prediction_length
        
        full_series_dict = {}
        full_series_dict_test = {}
        for sample in list(dataset.train):
            item_id = sample["item_id"]
            full_series_dict[item_id] = sample
        for sample in list(dataset.test):
            item_id = sample["item_id"]
            full_series_dict_test[item_id] = sample

        model = create_dynamight_model(cfg)
        model.full_series_dict = full_series_dict
        model.full_series_dict_test = full_series_dict_test

        setup = cfg.get("setup", "forecasting")  # 默认使用forecasting
        if setup == "forecasting":
            training_data = dataset.train
        elif setup == "missing_values":
            missing_values_splitter = OffsetSplitter(offset=-window_length)
            training_data, _ = missing_values_splitter.split(dataset.train)
        else:
            raise ValueError(f"Unknown setup {setup}")
        
        # 创建transforms并应用
        transformation = create_transforms(
            num_feat_dynamic_real=0,
            num_feat_static_cat=0,
            num_feat_static_real=0,
            time_features=model.time_features,
            prediction_length=prediction_length,
        )
        transformed_data = transformation.apply(training_data, is_train=True)
        
        return training_data, transformed_data, dataset, model, transformation




def verify_sample_indices(dataset):
    # Convert the training partition to a list for safe iteration/slicing.
    train_list = list(dataset.train)
    print('full_series_length:',dataset.metadata.total_length)
    # Determine full_series_length.
    if hasattr(dataset.metadata, "total_length"):
        full_series_length = dataset.metadata.total_length
    else:
        # Compute the maximum ending index among all samples.
        full_series_length = max(sample["global_start_idx"] + len(sample["target"]) for sample in train_list)
    
    print("Full series length (approx):", full_series_length)
    
    # Check the first 5 samples.
    for i, sample in enumerate(train_list[:5]):
        try:
            start_idx = sample["global_start_idx"]
        except KeyError:
            print(f"Sample {i}: global_start_idx not found!")
            continue
        window_length = len(sample["target"])
        if start_idx + window_length > full_series_length:
            print(f"Warning: Sample {i} with start index {start_idx} and window length {window_length} exceeds full series length!")
        else:
            print(f"Sample {i} is valid: global start index {start_idx}, window length {window_length}.")



def check_dataset_metadata(dataset):
    print("=== Dataset Metadata ===")
    print("Frequency:", dataset.metadata.freq)
    print("Prediction Length:", dataset.metadata.prediction_length)
    # If you have added extra fields, e.g., overall series length:
    if hasattr(dataset.metadata, "total_length"):
        print("Total Series Length:", dataset.metadata.total_length)
    print("========================")



def check_sample_metadata(dataset, num_samples=5):
    print("=== 检查前 {} 个样本的所有元数据 ===".format(num_samples))
    train_list = list(dataset.train)
    for i, sample in enumerate(train_list[:num_samples]):
        print(f"\n样本 {i}:")
        for key, value in sample.items():
            if isinstance(value, (list, np.ndarray)):
                try:
                    arr = np.array(value)
                    print(f"  {key}: {value} (类型: {type(value)}, 形状: {arr.shape})")
                except Exception as e:
                    print(f"  {key}: {value} (类型: {type(value)}，转换为数组出错：{e})")
            else:
                print(f"  {key}: {value} (类型: {type(value)})")
            
            if key == "start":
                try:
                    computed = timestamp_to_index(sample)
                    print(f"  computed global_start_idx: {computed}")
                except Exception as e:
                    print("  计算 global_start_idx 时出错：", e)
        print("------------------------------")
    print("==========================================")



def prepare_test_dataloader(config, is_train=False):
    """Prepare test dataloader and model for both god_dynamight (GluonTS) 
    and exp_dynamight (our custom) workflows.
    """
    # decide device up front
    if cfg.data.dataset == "gift_eval":
        td = load_gift_eval_datasets(cfg.data.root_path)
        from src.data.loaders import make_gluon_loaders_from_train_test
        _, test_dl = make_gluon_loaders_from_train_test(
            td.train, td.test, cfg
        )
        return test_dl
    device = torch.device(config.device_config.device if torch.cuda.is_available() else "cpu")

    # build out the save directory
    save_dir = Path.cwd() / 'temp' / config.log_dir / config.wandb.project / config.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)

    if config.model.type == "exp_dynamight":
        # --- custom ExpDynamight branch ---
        # data_provider returns (dataset, dataloader) for train/val/test
        _, test_loader = data_provider(config, flag="test")
        model = create_dynamight_model(config)
        model.to(device)
        return test_loader, model, device, save_dir

    else:
        # --- god_dynamight / GluonTS branch ---
        # prepare_dataset_and_transforms returns (train, transformed, dataset, model, transformation)
        training_data, transformed_data, dataset, model, transformation = (
            prepare_dataset_and_transforms(config)
        )
        from gluonts.dataset.split import OffsetSplitter
        from gluonts.dataset.loader import InferenceDataLoader, TrainDataLoader
        from gluonts.dataset.common import Cached
        from gluonts.torch.batchify import batchify
        from src.utils.train_utils import create_splitter
        # now pull out test split
        context_length   = config.data.context_length
        prediction_length = config.data.prediction_length
        test_dataset     = dataset.test

        # build the GluonTS splitter
        test_splitter = create_splitter(
            past_length=context_length + max(model.lags_seq),
            future_length=prediction_length,
            mode="val",
        )

        # apply transforms
        transformed_testdata = transformation.apply(test_dataset, is_train=False)


        # finally wrap in an InferenceDataLoader
        test_loader = InferenceDataLoader(
            Cached(transformed_testdata),
            batch_size=config.data.batch_size,
            transform=test_splitter,
            stack_fn=batchify,
        )

        # move model to device
        model.to(device)

        return test_loader, model, device, save_dir



