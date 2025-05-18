#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
timegrad_train_eval.py
Pure-Python training / inference / evaluation for TimeGrad.
"""

# ───────────────────────── imports & logging ─────────────────────────
import json, logging, math, os, pickle, random, time  #  time = NEW
from itertools import islice
from pathlib   import Path
from typing    import Any, Dict, List, Optional, Tuple

import hydra
import numpy  as np
import pandas as pd
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics       import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from tqdm.auto             import tqdm

from gluonts.dataset.common      import ListDataset
from gluonts.dataset.field_names import FieldName
from gluonts.evaluation          import MultivariateEvaluator
from gluonts.transform           import InstanceSampler
from pts                         import Trainer
from pts.model.time_grad         import TimeGradEstimator
from pts.feature                 import (
    lags_for_fourier_time_features_from_frequency,
    fourier_time_features_from_frequency,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

# ═════════════════════════════════ helpers ═══════════════════════════════════
class SlidingWindowSampler(InstanceSampler):
    def __call__(self, ts: np.ndarray) -> np.ndarray:
        a, b = self._get_bounds(ts)
        return np.arange(a, b + 1, dtype=int) if a <= b else np.empty(0, int)

def read_csv(csv_path: Path, freq: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
    if df.index.has_duplicates:
        drop = df.index.duplicated(keep="first").sum()
        df = df[~df.index.duplicated(keep="first")]
        log.warning(f"Dropped {drop} duplicate rows in {csv_path.name}")
    return df.asfreq(freq)

def ett_borders(is_hour: bool, seq_len: int) -> Tuple[slice, slice, slice]:
    month = 30 * 24 * (1 if is_hour else 4)
    tr, va, te = slice(0, 12*month), slice(12*month, 16*month), slice(16*month, 20*month)
    shift = lambda s: slice(max(0, s.start - seq_len), s.stop)
    return tuple(map(shift, (tr, va, te)))  # type: ignore

def time_split(df: pd.DataFrame, cfg: DictConfig):
    name, seq = cfg.data.name.lower(), cfg.model.seq_len
    if "etth" in name or "ettm" in name:
        tr, va, te = ett_borders("etth" in name, seq)
        return df.iloc[tr], df.iloc[va], df.iloc[te]
    n = len(df); n_tr, n_va = int(.7*n), int(.1*n)
    return df.iloc[:n_tr], df.iloc[n_tr:n_tr+n_va], df.iloc[n_tr+n_va:]

def fit_scaler(train_df: pd.DataFrame) -> StandardScaler:
    s = StandardScaler(); s.fit(train_df.values); return s
def scale_df(df: pd.DataFrame, s: StandardScaler):
    return pd.DataFrame(s.transform(df.values), index=df.index, columns=df.columns)

def to_listdataset(df: pd.DataFrame, freq: str) -> ListDataset:
    return ListDataset([{FieldName.START: df.index[0], FieldName.TARGET: df.values.T}],
                       freq=freq, one_dim_target=False)

def mae_from_agg(totals: dict, n_w: int, pl: int, d: int) -> float:
    return totals["abs_error"] / (n_w * pl * d)

def compute_sklearn_metrics(forecasts, targets, pl, d) -> Dict[str, Any]:
    y_true = np.concatenate([df.values.ravel() for df in targets])
    out = {"total_points": len(forecasts)*pl*d}
    for lab, q in {"mean": None, "median": .5, "q20": .2}.items():
        y_pred = np.concatenate([
            (fc.mean if q is None else fc.quantile(q)).T.ravel() for fc in forecasts
        ])
        out[f"{lab}_nans"] = int(np.isnan(y_pred).sum())
        out[f"mae_{lab}"]  = mean_absolute_error(y_true, y_pred)
        out[f"mse_{lab}"]  = mean_squared_error(y_true, y_pred)
    return out



# ═════════════════════════════════ main ══════════════════════════════════════
@hydra.main(config_path="./", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device   : {device}")

    run = None
    if cfg.logging.use_wandb:
        run = wandb.init(
            project=cfg.logging.project,
            name=f"TimeGrad_{cfg.data.name}_pl{cfg.model.pred_len}_sd{cfg.seed}",
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # ─────────────────── data ───────────────────
    csv_path = (Path(hydra.utils.get_original_cwd())/cfg.data.root_path/cfg.data.data_path
                if not os.path.isabs(cfg.data.root_path)
                else Path(cfg.data.root_path)/cfg.data.data_path)
    raw_df = read_csv(csv_path, cfg.data.freq)
    train_df, val_df, test_df = time_split(raw_df, cfg)
    scaler = fit_scaler(train_df)
    train_df, val_df, test_df = map(lambda df: scale_df(df, scaler),
                                    (train_df, val_df, test_df))

    freq, pl, seq = cfg.data.freq, cfg.model.pred_len, cfg.model.seq_len
    target_dim    = train_df.shape[1]
    lags_seq      = lags_for_fourier_time_features_from_frequency(freq)
    time_feats    = fourier_time_features_from_frequency(freq)
    history_len   = seq + max(lags_seq)
    input_size    = len(lags_seq)*target_dim + target_dim*cfg.model.embedding_dimension + \
                    sum(f(pd.date_range("2000-01-01", periods=1, freq=freq)).shape[0]
                        for f in time_feats)

    full_df = pd.concat([train_df, val_df, test_df])
    n_tr, n_va = len(train_df), len(val_df)
    val_slice  = full_df.iloc[n_tr-history_len : n_tr+n_va]
    test_slice = full_df.iloc[n_tr+n_va-history_len : ]
    for df in (val_slice, test_slice): df.columns = list(range(target_dim))
    test_slice.index = test_slice.index.to_period(freq)

    train_ds, val_ds, test_ds = map(lambda df: to_listdataset(df, freq),
                                    (train_df, val_slice, test_slice))

    sampler = SlidingWindowSampler(
        allow_empty_interval=False, axis=-1, min_past=history_len, min_future=pl
    )
    n_tr_w = len(sampler(train_df.values.T))
    n_va_w = len(sampler(val_slice.values.T))
    n_te_w = len(sampler(test_slice.values.T))

    # ─────────────────── Trainer & Estimator ───────────────────
    trainer = Trainer(
        device=device,
        epochs=cfg.trainer.epochs,
        learning_rate=cfg.trainer.lr,
        batch_size=cfg.trainer.batch_size,
        num_batches_per_epoch=max(1, math.ceil(n_tr_w/cfg.trainer.batch_size)),
        val_num_batches_per_epoch=math.ceil(n_va_w/cfg.trainer.batch_size),
        checkpoint_path=cfg.trainer.checkpoint_path,   # may be None
    )

    estimator = TimeGradEstimator(
        target_dim        = target_dim,
        prediction_length = pl,
        context_length    = seq,
        cell_type         = cfg.model.cell_type,
        input_size        = input_size,
        freq              = freq,
        loss_type         = cfg.model.loss_type,
        scaling           = cfg.model.scaling,
        diff_steps        = cfg.model.diff_steps,
        beta_schedule     = cfg.model.beta_schedule,
        beta_end          = cfg.model.beta_end,
        lags_seq          = lags_seq,
        time_features     = time_feats,
        trainer           = trainer,
    )
    estimator.train_sampler      = sampler
    estimator.validation_sampler = sampler
    estimator.test_sampler       = sampler

    # ─────────────────── train (or load) ───────────────────
    log.info("training / loading........")
    predictor = estimator.train(train_ds, validation_data=val_ds,
                                num_workers=cfg.trainer.num_workers)
    log.info("model ready.")

    # ═══════════════════ inference with timeout ════════════════════
    MAX_SECONDS = 5 * 60 * 60                          # ── NEW (5 h wall-clock)
    start_ts    = time.time()

    n_eval = min(n_te_w, cfg.evaluation.num_test_windows or n_te_w)
    out_dir = Path(os.getcwd()) / "test_generation"; out_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Predicting up to {n_eval} windows (timeout {MAX_SECONDS//3600} h)…")
    raw_fc = predictor.predict(test_ds, num_samples=cfg.evaluation.num_samples)
    forecasts: List = []
    for fc in tqdm(raw_fc, total=n_eval, desc="inference", unit="window"):
        forecasts.append(fc)
        if len(forecasts) >= n_eval:
            break
        if time.time() - start_ts > MAX_SECONDS:                         # ── NEW
            log.warning("Inference stopped – wall-clock limit exceeded.")
            break

    # immediate save
    pkl_path = out_dir / "forecasts.pkl"
    with pkl_path.open("wb") as f: pickle.dump(forecasts, f)
    log.info(f"{len(forecasts)} forecast windows saved → {pkl_path}")
    wandb.log({'forecasts_path_save': str(pkl_path)})


    # ═════════════════════════ evaluation ═════════════════════════
    # ───────────────────────── robust evaluation ─────────────────────────
    # (place immediately after  save forecasts.pkl)

    # 1) make sure the test slice is clean and PeriodIndex-ed
    if test_slice.index.has_duplicates:
        dup = test_slice.index.duplicated(keep="first").sum()
        test_slice = test_slice[~test_slice.index.duplicated(keep="first")]
        log.warning(f"Dropped {dup} duplicate timestamps from test set")

    if not isinstance(test_slice.index, pd.PeriodIndex):
        test_slice.index = test_slice.index.to_period(freq)

    # 2) build ground-truth windows, skipping any forecast that falls outside range
    targets, valid_forecasts = [], []
    skipped = 0
    for i, fc in enumerate(forecasts):
        if fc.index.min() < test_slice.index.min() or fc.index.max() > test_slice.index.max():
            log.warning(f"Skipping forecast {i} – outside test range")
            skipped += 1
            continue
        try:
            tgt = test_slice.loc[fc.index].copy()  # exact timestamp match
            targets.append(tgt)
            valid_forecasts.append(fc)
        except KeyError as e:
            log.error(f"Skipping forecast {i} due to KeyError: {e}")
            skipped += 1

    if not valid_forecasts:
        raise RuntimeError("No valid forecast windows to evaluate")

    n_w = len(valid_forecasts)
    D = target_dim  # already defined above
    log.info(f"Evaluation windows → kept: {n_w}, skipped: {skipped}")
    # wandb.log(f"Evaluation_windows_kept: {n_w}, skipped: {skipped}")

    # 3) GluonTS evaluator
    evaluator = MultivariateEvaluator(
        quantiles=np.linspace(0.05, 0.95, 19),
        target_agg_funcs={"sum": np.sum},
    )
    agg_metrics, item_metrics = evaluator(targets, valid_forecasts)
    mae_all = agg_metrics["abs_error"] / (n_w * pl * D)

    log.info(f"GluonTS MAE (all dims, all windows): {mae_all:.6f}")
    log.info(f"GluonTS MSE (aggregated):             {agg_metrics['MSE']:.6f}")

    wandb.log({"MAE_paper": mae_all, "MSE_paper": agg_metrics["MSE"],  **agg_metrics})


    # 4) sklearn cross-check (mean & median)
    y_true = np.concatenate([t.values.ravel() for t in targets])
    y_mean = np.concatenate([fc.mean.T.ravel() for fc in valid_forecasts])
    y_med = np.concatenate([fc.quantile(0.5).T.ravel() for fc in valid_forecasts])

    sk_metrics = {
        "sk_mae_mean": mean_absolute_error(y_true, y_mean),
        "sk_mse_mean": mean_squared_error(y_true, y_mean),
        "sk_mae_med": mean_absolute_error(y_true, y_med),
        "sk_mse_med": mean_squared_error(y_true, y_med),
    }
    log.info("Sklearn check:")
    for k, v in sk_metrics.items():
        log.info(f"  {k}: {v:.6f}")

    # 5) save the same artifacts as before
    json.dump(agg_metrics, open(out_dir / "agg_metrics.json", "w"), indent=2)
    item_metrics.to_csv(out_dir / "item_metrics.csv", index=False)
    pd.concat([df.reset_index(drop=True) for df in targets]).to_csv(
        out_dir / "targets.csv", index=False
    )
    log.info(f"All artifacts saved → {out_dir}")

    # 6) optional: log to wandb
    if run:
        wandb.log({**sk_metrics})
        run.finish()
    log.info("finished ")


# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
