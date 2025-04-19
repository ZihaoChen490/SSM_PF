

# TSDiff: An Unconditional Diffusion Model for Time Series
This is the repo we based on the the official implementation of the NeurIPS 2023 paper [*Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting*](https://arxiv.org/abs/2307.11494). In this paper, we propose *TSDiff*, an unconditional diffusion model for time series. Our proposed self-guidance mechanism enables conditioning TSDiff for downstream tasks during inference, without requiring auxiliary networks or altering the training procedure. Furthermore, our refinement scheme leverages the implicit density learned by the diffusion model to iteratively refine the predictions of base forecasters. Finally, we demonstrate the high quality of the synthetic time series by training downstrain models solely on generated data and introducing the *Linear Predictive Score (LPS)*.

```bash
conda create --name tsdiff --yes python=3.11 && conda activate tsdiff
conda activate tsdiff
pip install gluonts==0.12.8
pip install aeon torch einops omegaconf  lightning hydra-core matplotlib seaborn 
pip install wandb==0.18.7
pip install torchvision==0.20.1
pip install dtaidistance PyWavelets opt_einsum
pip install -U rich
pip install pytorch-lightning==1.9.5
```



# Running Summary:
We find that use a good pre-trained methods to obtain the model is important, so we go to the patchTST.


---

## Usage

### Training Models

Train models using the `train_model.py` and `train_cond_model.py` scripts for `TSDiff` and `TSDiff-Cond`, respectively. Sample configurations can be found in `configs/train_tsdiff.yaml` and `configs/train_tsdiff-cond.yaml`. Specific configurations used in the paper can be found in `configs/uncond` and `configs/cond`.

Example commands for regular (i.e., no missing values) forecasting:
```sh
# Train TSDiff on the Uber dataset for regular forecasting
CUDA_VISIBLE_DEVICES=2 python train_model.py --config-path config/uncond --config-name train_m4.yaml  wandb.name="m4_ud3"  pretrain_epochs=400 max_epochs=400 num_samples=20 # ckpt_path=diffbyol/diffbyol/m4_uncond_nn1/best_checkpoint.ckpt

# Train TSDiff on the M4 dataset for regular forecasting
CUDA_VISIBLE_DEVICES=3 python train_model.py  --config-path config/uncond --config-name train_uber_tlc.yaml wandb.name="uber_ud4" do_pretrain=true  pretrain_epochs=400 max_epochs=400 num_samples=30  sampler_params.scale=1.2

# Train TSDiff-Cond on the Uber dataset for regular forecasting
CUDA_VISIBLE_DEVICES=7 python train_cond_model.py --config-path config/cond --config-name wiki2000_nips.yaml  wandb.name="wiki_cd_flow1"  pretrain_epochs=1000 max_epochs=500 num_samples=20 do_pretrain=true

# Train TSDiff-Cond on the M4 dataset for regular forecasting
CUDA_VISIBLE_DEVICES=3 python train_cond_model.py  --config-path config/cond --config-name uber_tlc_hourly.yaml wandb.name="uber_cd_n1" do_pretrain=true  pretrain_epochs=200 max_epochs=400 num_samples=20  #sampler_params.scale=1.2

```

Note that for TSDiff we train only one model and all the missing value scenarios are evaluated using the same unconditional model. However, for TSDiff-Cond, one model is trained per missingness scenario.

### Evaluating Models
The unconditional models trained above can be used for the following tasks.

#### Predict using Observation Self-Guidance
Use the `forecast.py` script and `configs/guidance.yaml` config to run the forecasting experiments. Specific configurations used in the paper can be found in `configs/guidance/`.


#### Refine Predictions of Base Forecasters
Use `refinement_experiment.py` script and `configs/refinement.yaml` config to run the refinement experiments. Specific configurations used in the paper can be found in `configs/refinement/`.

Example commands:
```sh
# Refine predictions from the Linear model on the Solar dataset
CUDA_VISIBLE_DEVICES=3 python refinement_experiment.py --config-path configs/refinement/ --config-name solar_nips-linear.yaml --ckpt /path/to/ckpt

# Refine predictions from the DeepAR model on the M4 dataset
python refinement_experiment.py -c configs/refinement/m4_hourly-deepar.yaml --ckpt /path/to/ckpt
```
#### Train Downstream Models using Synthetic Data
Use `tstr_experiment.py` script and `configs/tstr.yaml` config to run the _train on synthetic-test on real_ experiments. Specific configurations used in the paper can be found in `configs/tstr/`.

Example commands:
```sh
# TSTR on the Solar Dataset
python src/tstr_experiment.py -c configs/tstr/solar_nips.yaml --ckpt /path/to/ckpt

# TSTR on the KDDCup Dataset
python tstr_experiment.py -c configs/tstr/kdd_cup_2018_without_missing.yaml --ckpt /path/to/ckpt
```
