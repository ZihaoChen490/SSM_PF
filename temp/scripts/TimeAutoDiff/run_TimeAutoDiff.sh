#!/usr/bin/env bash
set -euo pipefail

echo "Resolving project root..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
echo "Project root: $PROJECT_ROOT"
# Basic parameters (match configs/train_ETTh.yaml)
context_length=24         # preprocessing.seq_len
threshold=1               # preprocessing.threshold
device_id=0               # GPU device index
seed=42                   # random seed

# ETTh dataset parameters
dataset_name="ETTh"
filename="$PROJECT_ROOT/exp/TimeAutoDiff/Dataset/Single-Sequence/ETTh.csv"  # absolute path to dataset
num_rows=2000             # etth_dataset.num_rows

# Autoencoder hyperparameters
channels=64
hidden_size=200
ae_num_layers=1
learning_rate=0.0002
weight_decay=0.000001
ae_epochs=5000
batch_size=50
min_beta=0.00001
max_beta=0.1
emb_dim=128
time_dim=8
lat_dim=7

# Diffusion hyperparameters
hidden_dim=200
diff_num_layers=2
diffusion_steps=100
diff_epochs=5000
num_classes=${lat_dim}

# Plotting parameters
fig_width=33.1
fig_height=4.68
bins=50
output="etth.png"
dpi=500

# Navigate to the TimeAutoDiff directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$PROJECT_ROOT/exp/TimeAutoDiff"

# (Optional) Activate Python environment
# source /path/to/venv/bin/activate

echo "Running TimeAutoDiff with ETTh settings..."

# Execute with Hydra overrides
CUDA_VISIBLE_DEVICES=7 python Model\ Code/run_timeAutoDiff.py \
  --config-path ../configs \
  --config-name train_ETTh \
  preprocessing.seq_len=${context_length} \
  preprocessing.threshold=${threshold} \
  preprocessing.device=cuda:${device_id} \
  data.filename=${filename} \
  data.num_rows=${num_rows} \
  training_autoencoder.channels=${channels} \
  training_autoencoder.hidden_size=${hidden_size} \
  training_autoencoder.num_layers=${ae_num_layers} \
  training_autoencoder.lr=${learning_rate} \
  training_autoencoder.weight_decay=${weight_decay} \
  training_autoencoder.n_epochs=${ae_epochs} \
  training_autoencoder.batch_size=${batch_size} \
  training_autoencoder.min_beta=${min_beta} \
  training_autoencoder.max_beta=${max_beta} \
  training_autoencoder.emb_dim=${emb_dim} \
  training_autoencoder.time_dim=${time_dim} \
  training_autoencoder.lat_dim=${lat_dim} \
  training_diffusion.hidden_dim=${hidden_dim} \
  training_diffusion.num_layers=${diff_num_layers} \
  training_diffusion.diffusion_steps=${diffusion_steps} \
  training_diffusion.n_epochs=${diff_epochs} \
  training_diffusion.num_classes=${num_classes} \
  plotting.fig_width=${fig_width} \
  plotting.fig_height=${fig_height} \
  plotting.bins=${bins} \
  plotting.output=${output} \
  plotting.dpi=${dpi}
