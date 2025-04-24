import torch
from pathlib import Path
from gluonts.dataset.loader import InferenceDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from src.utils import create_splitter

from gluonts.dataset.split import OffsetSplitter

from src import diff_configs
from src.arch.god_dynamight import god_dynamight
from src.utils.train_utils import create_transforms_multifeatures,create_transforms
from src.data import get_gts_dataset, timestamp_to_index, get_gts_dataset_csv

import numpy as np
import pandas as pd




from gluonts.dataset.loader import TrainDataLoader
from gluonts.dataset.common import Cached
from gluonts.torch.batchify import batchify
from torch.utils.data import DataLoader
from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from src.data.data_factory import data_provider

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
        training_data, transformed_data, dataset, model_obj, transformation = prepare_dataset_and_transforms(cfg)
        # use same splitter for all three train-modes (pretrain, diffusion, finetune)
        splitter = create_splitter(
            past_length = cfg.data.context_length + max(model_obj.lags_seq),
            future_length = cfg.data.prediction_length,
            mode = "train"   # GluonTS only needs 'train' for fitting
        )
        TrainDataLoader(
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
                offset=-cfg["prediction_length"] * num_rolling_evals
            )
            _, val_gen = train_val_splitter.split(training_data)
            val_data = val_gen.generate_instances(
                cfg["prediction_length"], num_rolling_evals
            )
            return TrainDataLoader, val_data
        else:
            return TrainDataLoader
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
        # 实验模式：使用ExpDynamight
        from src.arch.exp_dynamight import ExpDynamight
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
            diffusion_mode=config.model.params.diffusion_mode
        )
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
            init_skip=config.model.params.init_skip,
            num_components=config.model.params.num_components,
            diffusion_mode=config.model.params.diffusion_mode
        )
    
    model.to(config.device_config.device)
    return model



def prepare_dataset_and_transforms(cfg):
    """准备数据集和转换"""
    torch.manual_seed(cfg.seed)
    
    # 获取数据集名称和频率
    dataset_name = cfg.get("dataset", "traffic")  # 默认使用traffic
    freq = cfg.get("freq", "H")  # 默认使用1H
    
    # 统一使用prediction_length和context_length
    context_length = cfg.data.context_length
    prediction_length = cfg.data.prediction_length
        
    print('context_length:',context_length,'prediction_length:',prediction_length)
    window_length = context_length + prediction_length
    model_type = cfg.model.type.lower()
    # 根据配置选择数据集加载方式
    if model_type == "exp_dynamight":
        # 实验模式：使用Dataset_Custom加载数据
        from src.data.data_factory import data_provider
        from src.data.data_loader import Dataset_Custom
        
        # 设置数据集参数
        # args = type('Args', (), {
        #     'dataset': dataset_name,
        #     'root_path': cfg.data.root_path,
        #     'data_path': cfg.data.data_path,
        #     'target': cfg.data.target,
        #     'features': cfg.data.features,
        #     'freq': freq,
        #     'seq_len': context_length,
        #     'label_len': context_length,
        #     'pred_len': prediction_length,
        #     'batch_size': cfg.data.batch_size,
        #     'num_workers': cfg.data.num_workers,
        #     'augmentation_ratio': 0,
        #     'embed': 'timeF',
        #     'setup': 'forecasting',
        #     'diff_configs': cfg.diffusion_config,
            
        #})
        
        # 加载数据集
        train_data, train_loader = data_provider(cfg, 'train')
        val_data, val_loader = data_provider(cfg, 'val')
        test_data, test_loader = data_provider(cfg, 'test')
        
        # 创建模型
        model = create_dynamight_model(cfg)
        
        # 创建transforms
        transformation = create_transforms(
            num_feat_dynamic_real=0,
            num_feat_static_cat=0,
            num_feat_static_real=0,
            time_features=model.time_features,
            prediction_length=prediction_length,
        )
        
        # 转换数据
        transformed_data = transformation.apply(train_data, is_train=True)
        
        return train_data, transformed_data, test_data, model, transformation
        
    else:
        # GluonTS模式：使用标准数据集加载
        dataset = get_gts_dataset(dataset_name, prediction_length=prediction_length)
        print('dataset.metadata.freq:',dataset.metadata.freq)
        print('freq',freq)
        assert dataset.metadata.freq.lower() == freq.lower()
        assert dataset.metadata.prediction_length == prediction_length
        
        # 构建完整序列字典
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

        # 根据配置拆分数据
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
    # 将 dataset.train 转换为列表以便于迭代
    train_list = list(dataset.train)
    for i, sample in enumerate(train_list[:num_samples]):
        print(f"\n样本 {i}:")
        for key, value in sample.items():
            # 如果值是 list 或者 numpy 数组，则尝试显示其形状
            if isinstance(value, (list, np.ndarray)):
                try:
                    arr = np.array(value)
                    print(f"  {key}: {value} (类型: {type(value)}, 形状: {arr.shape})")
                except Exception as e:
                    print(f"  {key}: {value} (类型: {type(value)}，转换为数组出错：{e})")
            else:
                print(f"  {key}: {value} (类型: {type(value)})")
            
            # 针对 start 字段，计算并打印 computed global_start_idx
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
    device = torch.device(config.device_config.device if torch.cuda.is_available() else "cpu")

    # build out the save directory
    save_dir = Path.cwd() / 'temp' / config.log_dir / config.wandb.project / config.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)

    if config.model.type == "exp_dynamight":
        # --- custom ExpDynamight branch ---
        # data_provider returns (dataset, dataloader) for train/val/test
        _, test_loader = data_provider(config, flag="test")

        # instantiate + move to device
        model = create_dynamight_model(config)
        model.to(device)

        return test_loader, model, device, save_dir

    else:
        # --- god_dynamight / GluonTS branch ---
        # prepare_dataset_and_transforms returns (train, transformed, dataset, model, transformation)
        training_data, transformed_data, dataset, model, transformation = (
            prepare_dataset_and_transforms(config)
        )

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



