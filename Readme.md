# Self-supervised Learning with diffusion in the latent space

This is the repo for the test platform for neuron latent diffusion, which implements the BLaDE scheduler (See:https://openreview.net/pdf?id=cLijWz05L2) and PatchTST (See:https://github.com/yuqinie98/PatchTST?tab=readme-ov-file). For energy-based model like Myow (See: https://nerdslab.github.io/myow/). 

```bash
python3 -m venv venv
source venv/bin/activate
pip install aeon torch einops omegaconf wandb lightning hydra-core
```


# Running Summary:
We find that use a good pre-trained methods to obtain the model is important, so we go to the patchTST.