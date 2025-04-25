#!/usr/bin/env python
import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gluonts.dataset.common import ListDataset
from gluonts.dataset.multivariate_grouper import MultivariateGrouper
from gluonts.dataset.repository.datasets import get_dataset
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.evaluation import MultivariateEvaluator

from pts.trainer import Trainer
from pts.model.time_grad import TimeGradEstimator

from config import get_configs  # your factory from configs/__init__.py

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="elec")
    p.add_argument("--name",  type=str, default="ddpm_d")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpu", type=int, default=4)
    p.add_argument("--prediction_length", type=int, default=96)
    p.add_argument("--context_length", type=int, default=96)

    return p.parse_args()


def plot(target, forecast, prediction_length):
    rows, cols = 4, 4
    fig, axs = plt.subplots(rows, cols, figsize=(24,24))
    axx = axs.ravel()

    ps = [50.0] + [50.0 + f*c/2 for c in (90.0,) for f in (-1,1)]
    p_sorted = sorted(set(ps))

    def alpha(p): return (p/100)**0.3

    for i, ax in enumerate(axx[: target.shape[0]]):
        target[-2*prediction_length:][i].plot(ax=ax)
        qs = [forecast.quantile(p/100)[:,i] for p in p_sorted]
        mid = len(p_sorted)//2
        pd.Series(qs[mid], index=forecast.index).plot(
            ax=ax, label="median", color="g"
        )
        for j in range(mid):
            ax.fill_between(
                forecast.index, qs[j], qs[-j-1],
                alpha=alpha(p_sorted[j]), color="g"
            )
    axx[0].legend(["obs","median","90% PI"])
    plt.tight_layout()

def main():
    args = parse_args()
    cfg = get_configs(dataset=args.dataset, name=args.name)
    cfg.prediction_length = args.prediction_length
    cfg.context_length    = args.context_length
    torch.manual_seed(cfg.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    # 1) load configs
    # 2) prepare data    
    dataset = get_dataset(args.dataset, regenerate=True,prediction_length=cfg.prediction_length)
    print(dataset.metadata)
    print(len(dataset.train))
    # group multivariate for test  
    train_grouper = MultivariateGrouper(
        max_target_dim=min(2000, int(dataset.metadata.feat_static_cat[0].cardinality))
    )
    test_grouper = MultivariateGrouper(
        num_test_dates=int(len(dataset.test) / len(dataset.train)),
        max_target_dim=min(2000, int(dataset.metadata.feat_static_cat[0].cardinality)),
    )


    dataset_train = train_grouper(dataset.train)
    dataset_test  = test_grouper(dataset.test)
    # 3) build Trainer + Estimator
    trainer=Trainer(
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        num_batches_per_epoch=cfg.num_batches_per_epoch,
        learning_rate=cfg.learning_rate,
        decay=cfg.weight_decay,
        device=device,
        wandb_mode='disabled',
        config=cfg,
    )

    estimator = TimeGradEstimator(
        input_size       = 1484,
        num_layers       = cfg.num_layers,
        dropout_rate     = cfg.dropout_rate,
        cell_type        = cfg.cell_type if hasattr(cfg, "cell_type") else "GRU",
        target_dim       = int(dataset.metadata.feat_static_cat[0].cardinality),
        diff_steps       = cfg.modeling.num_scales,
        prediction_length= cfg.prediction_length,
        context_length   = cfg.context_length,
        freq=              dataset.metadata.freq,
        scaling=          True,
        trainer          = trainer,
        lags_seq         = cfg.lags_seq if hasattr(cfg, "lags_seq") else None,
    )
        #
    if cfg.train:
        train_output = estimator.train_model(dataset_train, num_workers=8)
        predictor   = train_output.predictor
    else:
        trainnet      = estimator.create_training_network(device)
        trainnet.load_state_dict(torch.load(cfg.path))
        transformation = estimator.create_transformation()
        predictor      = estimator.create_predictor(transformation, trainnet, device)

    # 5) eval
    forecast_it, ts_it = make_evaluation_predictions(
        dataset=dataset_test,
        predictor=predictor,
        num_samples=100
    )
    forecasts = list(forecast_it)
    targets   = list(ts_it)

    # 6) plot first series
    plot(targets[0], forecasts[0], dataset.metadata.prediction_length)
    plt.savefig("forecast.png")

    # 7) metrics
    evaluator = MultivariateEvaluator(
        quantiles=(np.arange(20) / 20.0)[1:],
        target_agg_funcs={'sum': np.sum}
    )
    agg_metric, item_metrics = evaluator(targets, forecasts, num_series=len(dataset_test))
    metrics = {
        'CRPS':        agg_metric["mean_wQuantileLoss"],
        'ND':          agg_metric["ND"],
        'NRMSE':       agg_metric["NRMSE"],
        'CRPS-Sum':    agg_metric["m_sum_mean_wQuantileLoss"],
        'ND-Sum':      agg_metric["m_sum_ND"],
        'NRMSE-Sum':   agg_metric["m_sum_NRMSE"],
    }

    print(metrics)
    write_to_file(args, cfg, metrics, args.path)

if __name__=="__main__":
    main()
