import torch

from gluonts.dataset.split import OffsetSplitter

from src import diff_configs
from src.arch.god_dynamight import god_dynamight,god_dynamight_cond, god_dynamight_cond_RL
from src.utils.train_utils import create_transforms_multifeatures,create_transforms
from src.data import get_gts_dataset, timestamp_to_index, get_gts_dataset_csv






def create_dynamight_model(config):
    noise_observed = config.get("noise_observed", False)

    if noise_observed:
        model = god_dynamight_cond_RL(
            **getattr(diff_configs, config["diffusion_config"]),
            freq=config["freq"],
            use_features=config["use_features"],
            use_lags=config["use_lags"],
            normalization=config["normalization"],
            context_length=config["context_length"],
            prediction_length=config["prediction_length"],
            lr=config["lr"],
            init_skip=config["init_skip"],
            noise_observed=noise_observed,
        ) 
        # model = god_dynamight_cond(
        #     **getattr(diff_configs, config["diffusion_config"]),
        #     freq=config["freq"],
        #     use_features=config["use_features"],
        #     use_lags=config["use_lags"],
        #     normalization=config["normalization"],
        #     context_length=config["context_length"],
        #     prediction_length=config["prediction_length"],
        #     lr=config["lr"],
        #     init_skip=config["init_skip"],
        #     noise_observed=noise_observed,
        # ) 
    
    else:   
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
    model.to(config["device"])
    return model



def prepare_dataset_and_transforms(cfg):
    
    torch.manual_seed(cfg.seed)
    dataset_name = cfg["dataset"]
    freq = cfg["freq"]
    context_length = cfg["context_length"]
    prediction_length = cfg["prediction_length"]
    print('context_length:',context_length,'prediction_length:',prediction_length)
    window_length = context_length + prediction_length

    # 1. 加载数据集（并注入 global_start_idx、item_id 等信息）
    dataset = get_gts_dataset(dataset_name, prediction_length=prediction_length)
    print('dataset.metadata.freq:',dataset.metadata.freq)
    print('freq',freq)
    assert dataset.metadata.freq.lower() == freq.lower()
    assert dataset.metadata.prediction_length == prediction_length
    # 3. 构建完整序列字典（假设完整序列存储在 "target" 字段中）
    full_series_dict = {}
    full_series_dict_test = {}
    for sample in list(dataset.train):
        item_id = sample["item_id"]
        full_series_dict[item_id] = np.asarray(sample["target"]).squeeze()
    for sample in list(dataset.test):
        item_id = sample["item_id"]
        full_series_dict_test[item_id] = np.asarray(sample["target"]).squeeze()
    model = create_dynamight_model(cfg)
    model.full_series_dict = full_series_dict
    model.full_series_dict_test = full_series_dict_test

    # 5. 根据配置拆分数据
    if cfg["setup"] == "forecasting":
        training_data = dataset.train
    elif cfg["setup"] == "missing_values":
        missing_values_splitter = OffsetSplitter(offset=-window_length)
        training_data, _ = missing_values_splitter.split(dataset.train)
    else:
        raise ValueError(f"Unknown setup {cfg['setup']}")

    # 7. 创建 transforms 并应用
    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=model.time_features,
        prediction_length=prediction_length,
    )
    transformed_data = transformation.apply(training_data, is_train=True)

    return training_data, transformed_data, dataset, model, transformation



import numpy as np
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




