

# MeLD: Mixtures of Latent Diffusion Processes for Time Series Forecasting and Disentanglement
MeLD (Mixtures of Latent Diffusions) is a generative framework for time series forecasting that models data as the superposition of independently evolving latent diffusion processes. Built on top of the official implementation of TSDiff from NeurIPS 2023, MeLD introduces a Dirichlet mixture prior in the latent space, enabling disentangled, interpretable dynamics across multiple generative sources. Unlike standard diffusion models with a single latent trajectory, MeLD produces forecasts as the sum of latent components, each governed by its own dynamics. It achieves state-of-the-art performance on benchmarks like ETTh and Electricity while revealing meaningful structure through spectral analysis of its latents.


## Installation
```bash
#This settings is good for 3090 or 4090 GPUs
git clone git@github.com:nerdslab/great_explosion_murder_god_dynamight.git
cd great_explosion_murder_god_dynamight

#conda create --name tsdiff --yes python=3.11 && conda activate tsdiff
#conda activate tsdiff
python3.10 -m venv tsdiff310
pip install gluonts==0.12.8
pip install aeon torch einops omegaconf  lightning hydra-core matplotlib seaborn 
pip install wandb==0.18.7
pip install torchvision==0.20.1
pip install dtaidistance PyWavelets opt_einsum
pip install -U rich
pip install pytorch-lightning==1.9.5
pip install imageio patool sktime pykeops orjson
pip install torchtyping
```

---

## Usage

### Training Models
We have two stage of training:
```bash
./temp/scripts/table1/electricity/pretrain.sh
```