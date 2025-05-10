

# TSDiff: An Unconditional Diffusion Model for Time Series
This is the repo we based on the the official implementation of the NeurIPS 2023 paper [*Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting*](https://arxiv.org/abs/2307.11494). In this paper, we propose *TSDiff*, an unconditional diffusion model for time series. Our proposed self-guidance mechanism enables conditioning TSDiff for downstream tasks during inference, without requiring auxiliary networks or altering the training procedure. Furthermore, our refinement scheme leverages the implicit density learned by the diffusion model to iteratively refine the predictions of base forecasters. Finally, we demonstrate the high quality of the synthetic time series by training downstrain models solely on generated data and introducing the *Linear Predictive Score (LPS)*.

```bash
git clone git@github.com:nerdslab/great_explosion_murder_god_dynamight.git
cd great_explosion_murder_god_dynamight
./temp/scripts/table1/electricity/pretrain.sh


conda create --name tsdiff --yes python=3.11 && conda activate tsdiff
conda activate tsdiff
pip install gluonts==0.12.8
pip install aeon torch einops omegaconf  lightning hydra-core matplotlib seaborn 
pip install wandb==0.18.7
pip install torchvision==0.20.1
pip install dtaidistance PyWavelets opt_einsum
pip install -U rich
pip install pytorch-lightning==1.9.5
<<<<<<< HEAD
pip install imageio patool sktime pykeops json

=======
pip install imageio patool sktime pykeops orjson
>>>>>>> a1808a061656ca71f00831f5c11abec1c9706bce
```



# Running Summary:
We find that use a good pre-trained methods to obtain the model is important, so we go to the patchTST.


---

## Usage

### Training Models

Now usage is all change, I leave the scripts under the temp/scripts/