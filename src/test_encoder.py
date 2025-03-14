
import torch
from tqdm.auto import tqdm


from gluonts.evaluation import make_evaluation_predictions
from gluonts.dataset.field_names import FieldName

from utils import (
    create_splitter,
    MaskInput,
)
from src import light_Evaluator
from src import plot_past_and_predicted 
from sampler import DDPMGuidance, DDIMGuidance,latentDDPMGuidance, latentDDIMGuidance, EvalNoGuidance

import wandb

import os
import json
import torch


from tqdm import tqdm



guidance_map = {"ddpm": latentDDPMGuidance, "ddim": latentDDIMGuidance,"Eval":EvalNoGuidance}
def filter_metrics(metrics, select={"ND", "NRMSE", "mean_wQuantileLoss"}):
    return {m: metrics[m].item() for m in select}

def filter_all_metrics(metrics, select={"ND", "NRMSE", "mean_wQuantileLoss"}):
    return {m: metrics[m].item() for m in metrics.keys()}

def evaluate_guidance(
    config, model, test_dataset, transformation,save_dir ='./' ,wandb_logger=None, num_samples=100
):
    results = []
    if config["setup"] == "forecasting":
        missing_data_kwargs_list = [
            {
                "missing_scenario": "BM-E",
                "missing_values": config["prediction_length"],
            }
        ]
        config["missing_data_configs"] = missing_data_kwargs_list
    elif config["setup"] == "missing_values":
        missing_data_kwargs_list = config["missing_data_configs"]
    else:
        raise ValueError(f"Unknown setup {config['setup']}")

    Guidance = guidance_map[config["sampler"]]
    sampler_kwargs = config["sampler_params"]
    model.eval()
    for missing_data_kwargs in missing_data_kwargs_list:

        sampler = Guidance(
            model=model,
            prediction_length=config["prediction_length"],
            num_samples=num_samples,
            **missing_data_kwargs,
            **sampler_kwargs,
        )

        transformed_testdata = transformation.apply(
            test_dataset, is_train=False
        )
        test_splitter = create_splitter(
            past_length=config["context_length"] + max(model.lags_seq),
            future_length=config["prediction_length"],
            mode="test",
        )

        masking_transform = MaskInput(
            FieldName.TARGET,
            FieldName.OBSERVED_VALUES,
            config["context_length"],
            missing_data_kwargs["missing_scenario"],
            missing_data_kwargs["missing_values"],
        )
        test_transform = test_splitter + masking_transform
        print('Now we know the late was because the predictor')
        predictor = sampler.get_predictor(
            test_transform,
            batch_size=20 // num_samples,#1280 // num_samples,
            device=config["device"],
        )
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        print('Sure, we finnished the make_evaluation_predictions it')
        torch.cuda.empty_cache()
        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)

        evaluator = light_Evaluator(calculate_owa=False,num_workers=24 )
        print('now we know the late was due to the evaluator')
        metrics, _ = evaluator(tss, forecasts)
        past_targets = []
        pred_targets = []
        pred_forecasts = []
        cnt=0
        for ts, fcst in zip(tss, forecasts):
            # Extract past target data
            past_data = evaluator.extract_past_data(ts, fcst)
            pred_target = evaluator.extract_pred_target(ts, fcst)

            context_data = past_data[-config["context_length"]:] 
            # Print or process the extracted past targets
            #print(f"Past target for series {fcst.item_id}: {past_data}")
            past_targets.append(context_data)
            pred_targets.append(pred_target)
            pred_forecasts.append(fcst.samples)

        plot_past_and_predicted(
                    past_targets=past_targets,
                    pred_targets=pred_targets,
                    pred_forecasts=pred_forecasts,
                    num_series_to_plot=10,  # Plot the first 5 series
                    save_dir=save_dir,    # Directory to save plots
                    name="Forecast samples",
                    wandb_logger=wandb_logger)
        #plot_first([forecasts,past_targets], wandb_logger, save_dir,name="forecasts_sample",past_length=config["context_length"])
        metrics = filter_all_metrics(metrics)
        results.append(dict(**missing_data_kwargs, **metrics))
        # print(forecasts[0].samples.shape)
        # print(tss[0].shape)

    return results

def evaluate_autoencoder(
    config, 
    model,
    test_dataset,
    transformation,
    save_dir="./evaluation_results",
    wandb_logger=None,
    num_samples=100,
    channels_to_plot=3,
):
    results = []
    model.eval()
    if config["setup"] == "forecasting":
        missing_data_kwargs_list = [{"missing_scenario": "BM-E",
                "missing_values": config["prediction_length"],}]
        config["missing_data_configs"] = missing_data_kwargs_list
    elif config["setup"] == "missing_values":
        missing_data_kwargs_list = config["missing_data_configs"]
    else:
        raise ValueError(f"Unknown setup {config['setup']}")
    print('prediction_length',config["prediction_length"])
    print('context_length',config["context_length"])
    Guidance = guidance_map["Eval"]
    sampler_kwargs = config["sampler_params"]
    for missing_data_kwargs in missing_data_kwargs_list:
        sampler = Guidance(
            model=model,
            prediction_length=config["prediction_length"],
            num_samples=num_samples,
            **missing_data_kwargs,
            **sampler_kwargs,
        )

        transformed_testdata = transformation.apply(
            test_dataset, is_train=False
        )
        print('past_length',config["context_length"] + max(model.lags_seq))
        print('future_length',config["prediction_length"])
        test_splitter = create_splitter(
            past_length=config["context_length"] + max(model.lags_seq),
            future_length=config["prediction_length"],
            mode="test",
        )

        masking_transform = MaskInput(
            FieldName.TARGET,
            FieldName.OBSERVED_VALUES,
            config["context_length"],
            missing_data_kwargs["missing_scenario"],
            missing_data_kwargs["missing_values"],
        )
        test_transform = test_splitter + masking_transform
        
        
        print('Now we know the late was because the predictor')
        #torch.cuda.empty_cache()

        predictor = sampler.get_predictor(
            test_transform,
            batch_size=16, 
            device=config["device"],
        )
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        print('Sure, we finnished the make_evaluation_predictions it')

        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)

        evaluator = light_Evaluator(calculate_owa=True,num_workers=24 )
        print('now we know the late was due to the evaluator')
        metrics, _ = evaluator(tss, forecasts)
        metrics = filter_all_metrics(metrics)
        results.append(dict(**missing_data_kwargs, **metrics))
        if wandb_logger is not None:
            wandb_logger.experiment.log({
                "evaluation/MSE": metrics["MSE"],
                "evaluation/MAE": metrics["MAE_Coverage"],
            })
        else:
            print(f"Evaluation MSE: {metrics['MSE'].item():.6f}, MAE: {metrics['MAE_Coverage'].item():.6f}")
        past_targets = []
        pred_targets = []
        pred_forecasts = []
        cnt=0
        for ts, fcst in zip(tss, forecasts):
            # Extract past target data
            past_data = evaluator.extract_past_data(ts, fcst)
            pred_target = evaluator.extract_pred_target(ts, fcst)
            #print('pred_target',pred_target.shape)
            context_data = past_data[-config["context_length"]:] 
            #print('context_data',context_data.shape)
            # Print or process the extracted past targets
            #print(f"Past target for series {fcst.item_id}: {past_data}")
            past_targets.append(context_data)
            pred_targets.append(pred_target)
            pred_forecasts.append(fcst.samples)
        plot_past_and_predicted(
                    past_targets=past_targets,
                    pred_targets=pred_targets,
                    pred_forecasts=pred_forecasts,
                    num_series_to_plot=10,  # Plot the first 5 series
                    save_dir=save_dir,    # Directory to save plots
                    name="Forecast samples",
                    wandb_logger=wandb_logger)


    model.eval()

    return metrics

            
