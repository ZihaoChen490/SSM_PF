
Create conda env for this codebase by running: 
conda create -n <env_name> python=3.8 --no-default-packages -y  # Critical flag!
conda activate <env_name>

conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install gluonts>=0.9.0 holidays "numpy~=1.16" "pandas~=1.1" scipy tqdm matplotlib wandb
pip install scikit-learn

verify by running this:
 python -c "import torch, gluonts; print(f'PyTorch {torch.__version__}, GluonTS {gluonts.__version__}')"


 Please use newtry.pu
