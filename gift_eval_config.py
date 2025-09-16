#!/usr/bin/env python
"""
Gift-Eval 配置工具
根据Gift-Eval官方设置自动配置prediction_length和context_length
"""

import json
import os
from typing import Dict, Tuple, Optional

# Gift-Eval官方prediction length映射
M4_PRED_LENGTH_MAP = {
    "A": 6,   # 年
    "Q": 8,   # 季
    "M": 18,  # 月
    "W": 13,  # 周
    "D": 14,  # 日
    "H": 48,  # 小时
}

PRED_LENGTH_MAP = {
    "M": 12,  # 月
    "W": 8,   # 周
    "D": 30,  # 日
    "H": 48,  # 小时
    "T": 48,  # 分钟
    "S": 60,  # 秒
}

# Gift-Eval官方context length设置：{1, 2, 4, 8} × prediction_length
CONTEXT_MULTIPLIERS = [1, 2, 4, 8]

def get_prediction_length(dataset_name: str, frequency: str, term: str) -> int:
    """
    根据数据集名称、频率和term获取prediction length
    
    Args:
        dataset_name: 数据集名称 (如 "m4_yearly", "electricity")
        frequency: 频率 (如 "A", "Q", "M", "W", "D", "H")
        term: 类别 ("short", "medium", "long")
    
    Returns:
        prediction_length: 预测长度
    """
    # 标准化频率
    freq = frequency.upper()
    
    # 获取基础prediction length
    if "m4" in dataset_name.lower():
        base_pred_len = M4_PRED_LENGTH_MAP.get(freq, 12)
    else:
        base_pred_len = PRED_LENGTH_MAP.get(freq, 12)
    
    # 根据term应用倍数
    term_multipliers = {
        "short": 1,
        "medium": 2, 
        "long": 4
    }
    
    multiplier = term_multipliers.get(term.lower(), 1)
    return base_pred_len * multiplier

def get_context_length(prediction_length: int, multiplier: int = 4) -> int:
    """
    根据prediction length和倍数获取context length
    
    Args:
        prediction_length: 预测长度
        multiplier: 倍数，默认为4（Gift-Eval官方设置之一）
    
    Returns:
        context_length: 上下文长度
    """
    return prediction_length * multiplier

def get_optimal_context_length(dataset_name: str, frequency: str, term: str, 
                             strategy: str = "auto") -> int:
    """
    获取最优的context length
    
    Args:
        dataset_name: 数据集名称
        frequency: 频率
        term: 类别
        strategy: 策略 ("auto", "min", "max", "median")
    
    Returns:
        context_length: 上下文长度
    """
    pred_len = get_prediction_length(dataset_name, frequency, term)
    
    if strategy == "auto":
        # 根据数据集特性自动选择
        if "m4" in dataset_name.lower():
            # M4数据集通常使用较小的context
            multiplier = 2
        elif frequency in ["H", "T", "S"]:
            # 高频数据使用较大的context
            multiplier = 8
        elif frequency in ["D"]:
            # 日频数据使用中等context
            multiplier = 4
        else:
            # 其他使用默认
            multiplier = 4
    elif strategy == "min":
        multiplier = 1
    elif strategy == "max":
        multiplier = 8
    elif strategy == "median":
        multiplier = 4
    else:
        multiplier = int(strategy)
    
    return get_context_length(pred_len, multiplier)

def load_dataset_properties(gift_eval_root: str) -> Dict:
    """加载dataset_properties.json"""
    dp_path = os.path.join(gift_eval_root, "dataset_properties.json")
    with open(dp_path, 'r') as f:
        return json.load(f)

# 数据集名称映射表（处理带_missing后缀的数据集）
DATASET_NAME_MAPPING = {
    "saugeenday": "saugeen",
    "temperature_rain_with_missing": "temperature_rain", 
    "kdd_cup_2018_with_missing": "kdd_cup_2018",
    "car_parts_with_missing": "car_parts",
}

def get_dataset_config(dataset_name: str, term: str, gift_eval_root: str) -> Dict:
    """
    获取完整的数据集配置
    
    Args:
        dataset_name: 数据集名称 (如 "m4_yearly", "electricity")
        term: 类别 ("short", "medium", "long")
        gift_eval_root: Gift-Eval根目录
    
    Returns:
        config: 包含所有配置的字典
    """
    # 加载数据集属性
    props = load_dataset_properties(gift_eval_root)
    
    # 标准化名称为小写后进行映射与查找
    dataset_name_norm = (dataset_name or "").strip()
    dataset_name_lc = dataset_name_norm.lower()
    mapped_name = DATASET_NAME_MAPPING.get(dataset_name_lc, dataset_name_lc)
    
    if mapped_name not in props:
        raise ValueError(f"Dataset {dataset_name} (mapped to {mapped_name}) not found in properties")
    
    dataset_props = props[mapped_name]
    frequency = dataset_props["frequency"]
    num_variates = dataset_props["num_variates"]
    domain = dataset_props["domain"]
    
    # 计算prediction length
    pred_len = get_prediction_length(dataset_name, frequency, term)
    
    # 计算context length
    ctx_len = get_optimal_context_length(dataset_name, frequency, term)
    
    return {
        "dataset_name": dataset_name,
        "term": term,
        "frequency": frequency,
        "num_variates": num_variates,
        "domain": domain,
        "prediction_length": pred_len,
        "context_length": ctx_len,
        "lead_time": 0,  # Gift-Eval默认lead_time=0
    }

def print_dataset_info(dataset_name: str, term: str, gift_eval_root: str):
    """打印数据集信息"""
    config = get_dataset_config(dataset_name, term, gift_eval_root)
    
    print(f"=== {dataset_name}/{term} ===")
    print(f"Domain: {config['domain']}")
    print(f"Frequency: {config['frequency']}")
    print(f"Variables: {config['num_variates']}")
    print(f"Prediction Length: {config['prediction_length']}")
    print(f"Context Length: {config['context_length']}")
    print(f"Lead Time: {config['lead_time']}")

# 示例用法
if __name__ == "__main__":
    # 设置Gift-Eval根目录
    gift_eval_root = os.getenv("GIFT_EVAL", "temp/datasets/gift_eval")
    
    # 测试几个数据集
    test_datasets = [
        ("m4_yearly", "short"),
        ("electricity", "medium"), 
        ("bitbrains_fast_storage", "long"),
        ("jena_weather", "short"),
    ]
    
    for dataset, term in test_datasets:
        try:
            print_dataset_info(dataset, term, gift_eval_root)
            print()
        except Exception as e:
            print(f"Error with {dataset}/{term}: {e}")
            print()
