#!/usr/bin/env python3
import os
import sys
import json
import math
import argparse
import csv
from typing import List, Tuple, Dict, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader
from gluonts.model import evaluate_model
from gluonts.time_feature import get_seasonality

# ----------------------------
# Gift-Eval Dataset (本地 fork)
# ----------------------------
from src.gift_eval.data import Dataset  # 依赖你仓库里的 fork

# ----------------------------
# 你的模型
# ----------------------------
from src.arch.dpvae_enhanced import god_dynamight

# ----------------------------
# GluonTS 官方评测入口（官方推荐）
# ----------------------------
from gluonts.evaluation.backtest import make_evaluation_predictions  # 官方教程也推荐这个入口
from gluonts.evaluation import Evaluator
from gluonts.dataset.util import forecast_start
from gluonts.model.predictor import RepresentablePredictor
from gluonts.model.forecast import QuantileForecast

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
from gluonts.itertools import batcher
from gluonts.model import Forecast
from gluonts.model.forecast import QuantileForecast, SampleForecast
from tqdm.auto import tqdm
from typing import Iterable, List, Dict, Any, Iterator, Optional
import numpy as np
import torch
from tqdm import tqdm

from gluonts.dataset.util import forecast_start
from gluonts.model.forecast import SampleForecast, QuantileForecast

# 导入Gift-Eval配置工具
from gift_eval_config import get_dataset_config, get_optimal_context_length



# ============== 工具 ==============

def to_tensor_target(item_like) -> np.ndarray:
    """
    兼容 Gift-Eval test_data 里 (dict,) / (past_dict, future_dict) / dict 三种形态。
    返回 (T, C) 的 float32 numpy。
    """
    # (past, future) 二元组
    if isinstance(item_like, tuple):
        if len(item_like) == 2 and all(isinstance(d, dict) for d in item_like):
            past, fut = item_like
            past_t = np.asarray(past["target"], dtype=np.float32)
            if past_t.ndim == 1:
                past_t = past_t[:, None]
            elif past_t.shape[0] <= past_t.shape[1]:
                past_t = past_t.T
            ft = fut.get("future_target", fut.get("target", None))
            if ft is not None:
                ft = np.asarray(ft, dtype=np.float32)
                if ft.ndim == 1:
                    ft = ft[:, None]
                elif ft.shape[0] <= ft.shape[1]:
                    ft = ft.T
                return np.concatenate([past_t, ft], axis=0)
            return past_t
        # (dict,) 单元组
        if len(item_like) == 1 and isinstance(item_like[0], dict):
            item_like = item_like[0]
        else:
            raise TypeError(f"Unexpected test item tuple format: {type(item_like)} len={len(item_like)}")

    # 纯 dict
    if isinstance(item_like, dict):
        tgt = np.asarray(item_like["target"], dtype=np.float32)
        if tgt.ndim == 1:
            tgt = tgt[:, None]
        elif tgt.shape[0] <= tgt.shape[1]:
            tgt = tgt.T
        return tgt

    raise TypeError(f"Unsupported test item type: {type(item_like)}")


def make_windows(ts: np.ndarray, seq_len: int, pred_len: int, stride: int):
    """(T, C) -> 迭代器: (X: (L,C), Y: (H,C))"""
    T, C = ts.shape
    end = T - pred_len
    if end <= seq_len:
        x = np.zeros((seq_len, C), dtype=np.float32)
        x[-end:, :] = ts[:end, :]
        y = ts[end:end + pred_len, :]
        yield x, y
        return
    i = seq_len
    while i <= end:
        x = ts[i - seq_len:i, :]
        y = ts[i:i + pred_len, :]
        yield x, y
        i += stride


class GiftWindows(TorchDataset):
    """把 Gift-Eval 的 training_dataset 切成训练窗。"""
    def __init__(self, glt_dataset, seq_len: int, pred_len: int, stride: int):
        self.X, self.Y = [], []
        for item in glt_dataset:
            ts = to_tensor_target(item)  # (T, C)
            # 轻量缺失处理 + 裁剪，稳态训练
            ts = pd.DataFrame(ts).ffill().bfill().to_numpy(dtype=np.float32)
            ts = np.nan_to_num(ts, nan=0.0, posinf=0.0, neginf=0.0)
            for x, y in make_windows(ts, seq_len, pred_len, stride):
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    continue
                x = np.clip(x, -1e6, 1e6)
                y = np.clip(y, -1e6, 1e6)
                self.X.append(torch.from_numpy(x))
                self.Y.append(torch.from_numpy(y))
        if not self.X:
            raise RuntimeError("No training windows could be built (all invalid).")

    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.Y[i]


def train_model(model: nn.Module,
                train_loader: DataLoader,
                device: torch.device,
                epochs: int = 5,
                lr: float = 1e-4):
    """简洁稳定的训练循环，带 NaN 防护与梯度裁剪。"""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(1, epochs + 1):
        total, n = 0.0, 0
        for X, Y in train_loader:
            X = torch.nan_to_num(X.to(device), nan=0.0, posinf=0.0, neginf=0.0)
            Y = torch.nan_to_num(Y.to(device), nan=0.0, posinf=0.0, neginf=0.0)
            opt.zero_grad(set_to_none=True)
            loss, _ = model(X, Y)  # 你的 API: (loss, metrics)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()); n += 1
        print(f"[train] epoch {ep}/{epochs} loss={total / max(1, n):.6f}")


# ============== 预测器（GluonTS 期望的接口） ==============
class DynamightPredictor(RepresentablePredictor):
    def __init__(self, model, prediction_length, lead_time=0, ctx_len=336, device="cuda"):
        super().__init__(prediction_length=prediction_length)
        self.model = model.to(device).eval()
        self.lead_time = int(lead_time)
        self.ctx_len = ctx_len
        self.device = torch.device(device)

    def predict(self, dataset, **kwargs):
        for entry in dataset:
            tgt = np.asarray(entry["target"], dtype=np.float32)
            if tgt.ndim == 1:
                tgt = tgt[:, None]          # (T,1)
            T, C = tgt.shape
            H = self.prediction_length

            # 上下文：取最后 ctx_len 段（不足左侧 0 补齐）
            ctx = np.zeros((self.ctx_len, C), np.float32)
            take = max(0, min(self.ctx_len, T - H))
            if take > 0:
                ctx[-take:, :] = tgt[T - H - take:T - H, :]

            x = torch.from_numpy(ctx).unsqueeze(0).to(self.device)  # [1,L,C]
            with torch.no_grad():
                yhat = self.model.forecast(x).squeeze(0).detach().cpu().numpy()  # (H,C)

            # —— 保底清洗：先整体替换，再按通道兜底 —— #
            yhat = np.nan_to_num(yhat, nan=0.0, posinf=0.0, neginf=0.0)

            if not np.isfinite(yhat).all():
                # 用每个通道的最后一个已知历史值兜底；若没有历史，就用 0
                last_vals = ctx[-1, :] if take > 0 else np.zeros((C,), np.float32)
                mask = ~np.isfinite(yhat)
                for c in range(C):
                    if mask[:, c].any():
                        yhat[mask[:, c], c] = last_vals[c]

            #（可选）限制极端值，避免后续指标爆
            yhat = np.clip(yhat, -1e9, 1e9).astype(np.float32)

            yield QuantileForecast(
                forecast_arrays=np.stack([yhat], axis=0),  # 只有 mean
                forecast_keys=["mean"],
                start_date=forecast_start(entry),
            )


class ChronosPredictor(RepresentablePredictor):
    """Predictor wrapper used by our model during GluonTS evaluation.

    - Expects dict-like DataEntry with key "target".
    - Builds a zero-padded context of length ctx_len from history (excluding future).
    - Calls model.forecast(x) where x is [B,L,C] float32 tensor.
    - Returns QuantileForecast with mean only, robust to NaNs/Infs.
    """
    def __init__(self, model, prediction_length, lead_time=0, ctx_len=336, device="cuda"):
        super().__init__(prediction_length=prediction_length)
        self.model = model.to(device).eval()
        self.lead_time = int(lead_time)
        self.ctx_len = ctx_len
        self.device = torch.device(device)

    def _build_context(self, tgt: np.ndarray, pred_len: int) -> np.ndarray:
        # tgt: (T, C)
        T, C = tgt.shape
        ctx = np.zeros((self.ctx_len, C), dtype=np.float32)
        take = max(0, min(self.ctx_len, T - pred_len))
        if take > 0:
            hist = tgt[T - pred_len - take:T - pred_len, :]
            hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
            ctx[-take:, :] = hist
        return ctx

    def predict(self, dataset, **kwargs):
        H = self.prediction_length
        for entry in dataset:
            tgt = np.asarray(entry["target"], dtype=np.float32)
            if tgt.ndim == 1:
                tgt = tgt[:, None]
            # basic cleaning (as training did)
            try:
                tgt = pd.DataFrame(tgt).ffill().bfill().to_numpy(dtype=np.float32)
            except Exception:
                pass
            tgt = np.nan_to_num(tgt, nan=0.0, posinf=0.0, neginf=0.0)

            ctx = self._build_context(tgt, H)
            x = torch.from_numpy(ctx).unsqueeze(0).to(self.device)  # [1,L,C]

            with torch.no_grad():
                yhat = self.model.forecast(x).squeeze(0).detach().cpu().numpy()  # (H,C)

            # Guardrails against NaNs/Infs and extreme values
            yhat = np.nan_to_num(yhat, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.isfinite(yhat).all():
                last = ctx[-1:, :]  # shape (1, C)
                mask = ~np.isfinite(yhat)
                for c in range(yhat.shape[1]):
                    if mask[:, c].any():
                        yhat[mask[:, c], c] = last[0, c]
            yhat = np.clip(yhat.astype(np.float32), -1e9, 1e9)

            yield QuantileForecast(
                forecast_arrays=np.stack([yhat], axis=0),
                forecast_keys=["mean"],
                start_date=forecast_start(entry),
            )

# ============== 任务枚举（自动跑全套） ==============

def list_all_tasks(gift_root: str) -> List[Tuple[str, str, str]]:
    """
    扫描 $GIFT_EVAL 目录，枚举 “name[/freq]/term”，对每个数据集尝试 term in {short, long}。
    存在即加入任务列表，不存在就跳过。
    """
    tasks = []
    for ds in sorted(os.listdir(gift_root)):
        if ds.startswith("."):
            continue
        ds_path = os.path.join(gift_root, ds)
        if not os.path.isdir(ds_path):
            continue

        # 有频率子目录
        subdirs = [d for d in os.listdir(ds_path)
                   if os.path.isdir(os.path.join(ds_path, d)) and not d.startswith(".")]
        candidates = [f"{ds}/{sd}" for sd in subdirs] if subdirs else [ds]

        for name_full in candidates:
            for term in ("short", "long"):
                try:
                    _ = Dataset(name=name_full, term=term, to_univariate=False)
                    # 能构造说明 term 存在
                    parts = name_full.split("/")
                    if len(parts) == 2:
                        tasks.append((parts[0], parts[1], term))
                    else:
                        tasks.append((parts[0], None, term))
                except Exception:
                    pass
    # 去重
    uniq = []
    seen = set()
    for t in tasks:
        key = "/".join([t[0], t[1] or "None", t[2]])
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return uniq


def parse_task(s: str):
    parts = s.split("/")
    if len(parts) == 2:
        return parts[0], None, parts[1]
    elif len(parts) == 3:
        return parts[0], parts[1], parts[2]
    else:
        raise ValueError(f"Bad task: {s}")

def get_lead_time(name: str, freq: str, term: str) -> int:
    """
    根据数据集特性自动设置lead_time
    
    Lead Time 设置原则：
    - 高频数据（H, T, S）：lead_time = 0 或 1
    - 中频数据（D, W）：lead_time = 0 到 7
    - 低频数据（M, Q, A）：lead_time = 0 到 12
    
    对于Gift-Eval数据集：
    - 大多数数据集使用 lead_time = 0（即预测长度就是prediction_length）
    - 某些特殊数据集可能需要非零lead_time
    """
    # 根据频率设置基础lead_time
    if freq in ["H", "T", "S"]:  # 高频数据
        base_lead_time = 0
    elif freq in ["D", "W"]:  # 中频数据
        base_lead_time = 0
    elif freq in ["M", "Q", "A"]:  # 低频数据
        base_lead_time = 0
    else:
        base_lead_time = 0
    
    # 根据数据集名称的特殊规则
    special_cases = {
        "electricity": 0,  # 电力数据，实时预测
        "LOOP_SEATTLE": 0,  # 交通数据，实时预测
        "SZ_TAXI": 0,  # 出租车数据，实时预测
        "ett1": 0,  # ETT数据，实时预测
        "ett2": 0,  # ETT数据，实时预测
        "solar": 0,  # 太阳能数据，实时预测
        "hospital": 0,  # 医院数据，实时预测
        "m4": 0,  # M4竞赛数据，标准设置
    }
    
    # 检查是否有特殊规则
    for key, lead_time in special_cases.items():
        if key.lower() in name.lower():
            return lead_time
    
    return base_lead_time




@dataclass
class ModelConfig:
    quantile_levels: Optional[List[float]] = None
    forecast_keys: List[str] = field(init=False)
    statsforecast_keys: List[str] = field(init=False)
    intervals: Optional[List[int]] = field(init=False)

    def __post_init__(self):
        self.forecast_keys = ["mean"]
        self.statsforecast_keys = ["mean"]
        if self.quantile_levels is None:
            self.intervals = None
            return

        intervals = set()

        for quantile_level in self.quantile_levels:
            interval = round(200 * (max(quantile_level, 1 - quantile_level) - 0.5))
            intervals.add(interval)
            side = "hi" if quantile_level > 0.5 else "lo"
            self.forecast_keys.append(str(quantile_level))
            self.statsforecast_keys.append(f"{side}-{interval}")

        self.intervals = sorted(intervals)




def _batcher(it: Iterable[Dict[str, Any]], batch_size: int) -> Iterator[List[Dict[str, Any]]]:
    """Yield lists of up to batch_size entries from an iterator."""
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


class GodDynamightPredictor:
    """A minimal predictor wrapper for your `god_dynamight` model that returns GluonTS Forecasts.
    """
    def __init__(
        self,
        model: torch.nn.Module,
        prediction_length: int,
        ctx_len: int = 336,
        device: str = "cuda",
        num_samples: int = 1,
        lead_time: int = 0,
        clip_value: Optional[float] = 1e6,
    ):
        self.pipeline = model.eval().to(device)
        self.prediction_length = int(prediction_length)
        self.lead_time = lead_time
        self.ctx_len = int(ctx_len)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_samples = int(num_samples)
        self.clip_value = clip_value

    @torch.no_grad()
    def predict(
        self,
        test_data_input: Iterable[Dict[str, Any]],
        batch_size: int = 512,
        show_progress: bool = True,
    ) -> List:
        """
        Convert an iterable of GluonTS DataEntry dicts into a list of Forecast objects.
        """
        forecasts = []
        pipeline = self.pipeline

        # OOM 自适应 batch size
        while True:
            try:
                # Generate forecast samples
                forecast_outputs = []
                for batch in tqdm(batcher(test_data_input, batch_size=batch_size)):
                    # 构建批次张量 [B, L, C]
                    batch_tensors = []
                    for entry in batch:
                        tgt = np.asarray(entry["target"], dtype=np.float32)
                        if tgt.ndim == 1:
                            tgt = tgt[:, None]  # [T, 1]
                        
                        # 构建上下文窗口
                        L = self.ctx_len
                        H = self.prediction_length
                        ctx = np.zeros((L, tgt.shape[1]), dtype=np.float32)
                        take = max(0, min(L, tgt.shape[0] - H))
                        if take > 0:
                            ctx[-take:, :] = tgt[tgt.shape[0] - H - take:tgt.shape[0] - H, :]
                        
                        batch_tensors.append(torch.from_numpy(ctx))
                    
                    # 堆叠成批次张量 [B, L, C]
                    batch_tensor = torch.stack(batch_tensors).to(self.device)
                    
                    # 调用模型预测
                    yhat = pipeline.forecast(batch_tensor)  # [B, H, C]
                    if isinstance(yhat, (tuple, list)):
                        yhat = yhat[0]
                    yhat = yhat.detach().cpu().numpy()
                    
                    forecast_outputs.append(yhat)
                forecast_outputs = np.concatenate(forecast_outputs, axis=0)
                break
            except torch.cuda.OutOfMemoryError:
                print(
                    f"OutOfMemoryError at batch_size {batch_size}, reducing to {batch_size // 2}"
                )
                batch_size //= 2

        # Convert forecast samples into gluonts Forecast objects
        forecasts = []
        for item, ts in zip(forecast_outputs, test_data_input):
            forecast_start_date = ts["start"] + len(ts["target"])
            forecasts.append(
                    SampleForecast(samples=item, start_date=forecast_start_date)
                )

            # if pipeline.forecast_type == ForecastType.SAMPLES:
            #     forecasts.append(
            #         SampleForecast(samples=item, start_date=forecast_start_date)
            #     )
            # elif pipeline.forecast_type == ForecastType.QUANTILES:
            #     forecasts.append(
            #         QuantileForecast(
            #             forecast_arrays=item,
            #             forecast_keys=list(map(str, pipeline.quantiles)),
            #             start_date=forecast_start_date,
            #         )
            #     )

        return forecasts


# ============== 主流程 ==============
from gluonts.ev.metrics import (
    MAE,
    MAPE,
    MASE,
    MSE,
    MSIS,
    ND,
    NRMSE,
    RMSE,
    SMAPE,
    MeanWeightedSumQuantileLoss,
)

# Instantiate the metrics
metrics = [
    MSE(forecast_type="mean"),
    MSE(forecast_type=0.5),
    MAE(),
    MASE(),
    MAPE(),
    SMAPE(),
    MSIS(),
    RMSE(),
    NRMSE(),
    ND(),
    MeanWeightedSumQuantileLoss(
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default=None,
                    help="逗号分隔的 name/freq/term 或 name/term；留空则自动遍历 $GIFT_EVAL 全部可用任务")
    ap.add_argument("--results_dir", type=str, default="results/god-dynamight")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--stride", type=int, default=None,
                    help="训练窗步长，默认=prediction_length")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--num_components", type=int, default=7)
    ap.add_argument("--tree_depth", type=int, default=3)
    ap.add_argument("--leaf_kernel", type=int, default=5)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--ctx_len", type=int, default=336)
    ap.add_argument("--tasks_csv", type=str, default=None, help="CSV 文件路径，包含一列名为 'dataset' 的数据集列表（如 electricity/15T/short）。若提供则覆盖 --tasks。")
    ap.add_argument("--max_tasks", type=int,default=None,help="可选：只跑前 N 个任务做快速冒烟测试。")
    ap.add_argument("--seq_len", type=int, default=336)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 个任务")
    ap.add_argument("--take", type=int, default=None, help="只取前 K 个任务")
    ap.add_argument("--start_from", type=str, default=None, help="从某个 'name/freq/term' 开始（不含它之前的）")
    ap.add_argument("--skip_names", type=str, default="", help="逗号分隔，需要排除的任务名")
    ap.add_argument("--resume_from_results", action="store_true",
                    help="从已存在的 results CSV 中读取已完成任务并跳过")
    ap.add_argument("--log_file", type=str, default=None, help="Optional: write all stdout/stderr to this log file (tee)")
    args = ap.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    # Optional tee logger
    if args.log_file:
        import sys
        class Tee:
            def __init__(self, *streams):
                self.streams = streams
            def write(self, data):
                for s in self.streams:
                    try:
                        s.write(data)
                        s.flush()
                    except Exception:
                        pass
            def flush(self):
                for s in self.streams:
                    try:
                        s.flush()
                    except Exception:
                        pass
            def isatty(self):
                try:
                    return all(getattr(s, "isatty", lambda: False)() for s in self.streams)
                except Exception:
                    return False
        log_path = args.log_file
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        log_f = open(log_path, "a", buffering=1)
        sys.stdout = Tee(sys.stdout, log_f)
        sys.stderr = Tee(sys.stderr, log_f)

    ALIASES = {
    "car_parts": "car_parts_with_missing",
    "loop_seattle": "LOOP_SEATTLE",
    "sz_taxi": "SZ_TAXI",
    "m_dense": "M_DENSE",
    "kdd_cup_2018": "kdd_cup_2018_with_missing",
    "car_parts": "car_parts_with_missing",
    "temperature_rain": "temperature_rain_with_missing",
    "saugeen": "saugeenday",
    }

    gift_root = os.getenv("GIFT_EVAL", None)
    if not gift_root:
        raise RuntimeError("请先设置环境变量 GIFT_EVAL=Gift-Eval 数据目录")
    prop_path = os.path.join(gift_root, "dataset_properties.json")
    dataset_properties_map: Dict = {}
    if os.path.isfile(prop_path):
        with open(prop_path, "r") as f:
            dataset_properties_map = json.load(f)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 任务列表
    if args.tasks:
        # 支持 name/freq/term 或 name/term
        tasks = [parse_task(t.strip()) for t in args.tasks.split(",") if t.strip()]
    else:
        tasks = list_all_tasks(gift_root)
    if args.tasks_csv:
        df = pd.read_csv(args.tasks_csv)
        if "dataset" not in df.columns:
            raise ValueError(f"'dataset' 列在 {args.tasks_csv} 中不存在")
        tasks = [str(v).strip() for v in df["dataset"].tolist() if str(v).strip()]
    else:
        tasks = [t.strip() for t in (args.tasks or "").split(",") if t.strip()]

    if args.max_tasks is not None:
        tasks = tasks[: args.max_tasks]
    # 2.1 跳过前 N 个
    if args.skip > 0:
        tasks = tasks[args.skip:]

    # 2.2 只取前 K 个
    if args.take is not None:
        tasks = tasks[: args.take]

    # 2.3 从某个任务开始（丢弃它之前的所有）
    if args.start_from:
        if args.start_from in tasks:
            idx = tasks.index(args.start_from)
            tasks = tasks[idx:]    # 若想“开始后第一个”再跑，把 idx+1
        else:
            print(f"[WARN] start_from={args.start_from} 不在任务列表里，忽略。")

    rows = []

    for task in tasks:
        name, freq, term = parse_task(task)
        name = ALIASES.get(name, name)
        print(f"\n=== Task: {name}/{freq}/{term} ===")

        root = os.getenv("GIFT_EVAL")
        base = os.path.join(root, name)
        use_freq = (freq is not None) and os.path.isdir(os.path.join(base, freq))
        ds_name_full = f"{name}/{freq}" if use_freq else name

        probe = Dataset(name=ds_name_full, term=term, to_univariate=False)
        to_univariate = False if probe.target_dim == 1 else True
        ds    = Dataset(name=ds_name_full, term=term, to_univariate=to_univariate)
        pred_len = ds.prediction_length
        
        # 使用Gift-Eval官方设置自动配置context length
        dataset_config = get_dataset_config(name.lower(), term, os.getenv("GIFT_EVAL"))
        print(f"[Config] Dataset config: {dataset_config}")
        print(f"[Config] Context length: {dataset_config['context_length']}")
        seq_len = dataset_config["context_length"]
        print(f"[Config] Using official context length: {seq_len}")        
        stride   = args.stride or pred_len

        # 训练数据
        train_ds = GiftWindows(ds.training_dataset, seq_len=seq_len, pred_len=pred_len, stride=stride)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

        # 模型
        sample_item = next(iter(ds.training_dataset))
        C = to_tensor_target(sample_item).shape[1]
        model = god_dynamight(
            input_dim=C,
            hidden_dim=args.hidden_dim,
            output_dim=C,
            step_emb=0,
            num_residual_blocks=args.num_layers,
            num_features=0,
            num_components=args.num_components,
            residual_block="dwglu",
            dropout=args.dropout,
            init_skip=True,
            stick_alpha=1.0,
            seq_len=seq_len,
            pred_len=pred_len,
            latent_dim=32,
            pretrain_mode=True,
        )

        # 训练
        train_model(model, train_loader, device, epochs=args.epochs, lr=1e-4)

        # 根据数据集特性设置lead_time
        lead_time = get_lead_time(name, freq or "D", term)
        print(f"[Config] Dataset: {name}/{freq}/{term}, Lead time: {lead_time}")
        
        # 使用自定义预测器直接生成 Forecast 列表
        predictor = GodDynamightPredictor(
            model=model,
            prediction_length=pred_len,
            lead_time=lead_time,
            ctx_len=seq_len,
            device=str(device),
            num_samples=100,
        )
        # forecasts = predictor.predict(ds.test_data.input, batch_size=512, show_progress=True)
        # # 使用predictor来获取test data，而不是make_evaluation_predictions
        # tss = []
        # for entry in ds.test_data.input:
        #     # 获取真实值
        #     if hasattr(entry, "target"):
        #         target = np.asarray(entry["target"], dtype=np.float32)
        #     else:
        #         target = np.asarray(entry, dtype=np.float32)
        #     tss.append(target)
        # evaluator = Evaluator(
        #     quantiles=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9],
        #     allow_nan_forecast=True,           # ← 关键
        #     ignore_invalid_values=True,        # 忽略 ts 中的 NaN/Inf
        #     # aggregation_strategy 默认 aggregate_no_nan
        # )
        season_length = get_seasonality(ds.freq)
        res = evaluate_model(
            predictor,
            test_data=ds.test_data,
            metrics=metrics,
            batch_size=1024,
            axis=None,
            mask_invalid_label=True,
            allow_nan_forecast=False,
            seasonality=season_length,
        )

        # Evaluate on validation dataset (MSE[mean], MAE)
        val_metrics = [
            MSE(forecast_type="mean"),
            MAE(),
        ]
        val_res = evaluate_model(
            predictor,
            test_data=ds.validation_dataset,
            metrics=val_metrics,
            batch_size=1024,
            axis=None,
            mask_invalid_label=True,
            allow_nan_forecast=False,
            seasonality=season_length,
        )

        # 定义变量
        ds_config = f"{name}/{freq or 'None'}/{term}"
        model_name = "god-dynamight"
        ds_key = name.lower()
        
        # 创建输出目录和CSV文件路径
        out_dir = args.results_dir
        os.makedirs(out_dir, exist_ok=True)
        out_csv = os.path.join(out_dir, "all_results.csv")
        val_csv = os.path.join(out_dir, "val_results.csv")
        
        # 如果是第一次运行，写入CSV表头
        if not os.path.exists(out_csv):
            with open(out_csv, "w", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    "dataset",
                    "model", 
                    "eval_metrics/MSE[mean]",
                    "eval_metrics/MSE[0.5]",
                    "eval_metrics/MAE[0.5]",
                    "eval_metrics/MASE[0.5]",
                    "eval_metrics/MAPE[0.5]",
                    "eval_metrics/sMAPE[0.5]",
                    "eval_metrics/MSIS",
                    "eval_metrics/RMSE[mean]",
                    "eval_metrics/NRMSE[mean]",
                    "eval_metrics/ND[0.5]",
                    "eval_metrics/mean_weighted_sum_quantile_loss",
                    "domain",
                    "num_variates"
                ])

        # 如果是第一次运行，写入验证CSV表头
        if not os.path.exists(val_csv):
            with open(val_csv, "w", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    "dataset",
                    "model",
                    "val_metrics/MSE[mean]",
                    "val_metrics/MAE[0.5]",
                ])
        
        # 格式化数值，确保与DLinear基线格式一致
        def format_metric(value):
            """格式化指标值，保持与DLinear基线一致的有效数字"""
            if isinstance(value, (int, float)):
                if value >= 1000:
                    return f"{value:.0f}"  # 大数值不保留小数
                elif value >= 1:
                    return f"{value:.2f}"  # 中等数值保留2位小数
                else:
                    return f"{value:.3f}"  # 小数值保留3位小数
            return str(value)
        
        # 获取数据集属性
        domain = dataset_properties_map.get(ds_key, {}).get("domain", "Unknown")
        num_variates = dataset_properties_map.get(ds_key, {}).get("num_variates", to_tensor_target(sample_item).shape[1])
        
        # 格式化数值
        mse_mean = format_metric(res["MSE[mean]"][0])
        mse_50 = format_metric(res["MSE[0.5]"][0])
        mae_50 = format_metric(res["MAE[0.5]"][0])
        mase_50 = format_metric(res["MASE[0.5]"][0])
        mape_50 = format_metric(res["MAPE[0.5]"][0])
        smape_50 = format_metric(res["sMAPE[0.5]"][0])
        msis = format_metric(res["MSIS"][0])
        rmse_mean = format_metric(res["RMSE[mean]"][0])
        nrmse_mean = format_metric(res["NRMSE[mean]"][0])
        nd_50 = format_metric(res["ND[0.5]"][0])
        quantile_loss = format_metric(res["mean_weighted_sum_quantile_loss"][0])
        
        # Append the results to the CSV file
        with open(out_csv, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                ds_config,                    # dataset
                model_name,                   # model
                mse_mean,                     # eval_metrics/MSE[mean]
                mse_50,                       # eval_metrics/MSE[0.5]
                mae_50,                       # eval_metrics/MAE[0.5]
                mase_50,                      # eval_metrics/MASE[0.5]
                mape_50,                      # eval_metrics/MAPE[0.5]
                smape_50,                     # eval_metrics/sMAPE[0.5]
                msis,                         # eval_metrics/MSIS
                rmse_mean,                    # eval_metrics/RMSE[mean]
                nrmse_mean,                   # eval_metrics/NRMSE[mean]
                nd_50,                        # eval_metrics/ND[0.5]
                quantile_loss,                # eval_metrics/mean_weighted_sum_quantile_loss
                domain,                       # domain
                num_variates                  # num_variates
            ])

        # Append validation results (MSE/MAE) to val_results.csv with formatting
        with open(val_csv, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                ds_config,
                model_name,
                format_metric(val_res["MSE[mean]"][0]),
                format_metric(val_res["MAE[0.5]"][0]),
            ])


    # 输出
    out_dir = args.results_dir
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "all_results.csv")
    # CSV文件已经在循环中逐行写入，不需要再次写入
    # pd.DataFrame(rows).to_csv(out_csv, index=False)

    out_cfg = os.path.join(out_dir, "config.json")
    with open(out_cfg, "w") as f:
        json.dump(
            {
                "model": "god-dynamight",
                "model_type": "deep-learning",
                "model_dtype": "float32",
                "model_link": "",
                "org": "local",
                "testdata_leakage": "No",
            },
            f, indent=2,
        )
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {out_cfg}")
    print("Done.")


if __name__ == "__main__":
    main()
