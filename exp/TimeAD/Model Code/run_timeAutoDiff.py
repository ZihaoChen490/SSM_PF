import os
import pandas as pd
import torch
import matplotlib.pyplot as plt
import hydra
from omegaconf import DictConfig
import timeautoencoder as tae
import timediffusion as tdf
import DP as dp
import process_edited as pce




@hydra.main(config_path="configs", config_name="config")
def main(cfg: DictConfig):
    # ------- Load and preprocess Hurricane data -------
    data_name = cfg.data.name
    filename = cfg.data.filename
    print(f"Loading data for {data_name} from {filename}")
    real_df = pd.read_csv(filename)
    real_df1 = real_df.drop('date', axis=1).iloc[:cfg.data.num_rows, :]
    real_df2 = real_df.iloc[:cfg.data.num_rows, :]

    # Split into sequences
    processed_data = dp.splitData(
        real_df1,
        cfg.preprocessing.seq_len,
        cfg.preprocessing.threshold
    )
    time_info = dp.splitTimeData(real_df2, processed_data.shape[1]).to(cfg.preprocessing.device)
    time_info = time_info.to(cfg.preprocessing.device).float()
    # ------- Train autoencoder -------
    ae_ds = tae.train_autoencoder(
        real_df1,
        processed_data,
        cfg.training_autoencoder.channels,
        cfg.training_autoencoder.hidden_size,
        cfg.training_autoencoder.num_layers,
        cfg.training_autoencoder.lr,
        cfg.training_autoencoder.weight_decay,
        cfg.training_autoencoder.n_epochs,
        cfg.training_autoencoder.batch_size,
        cfg.preprocessing.threshold,
        cfg.training_autoencoder.min_beta,
        cfg.training_autoencoder.max_beta,
        cfg.training_autoencoder.emb_dim,
        cfg.training_autoencoder.time_dim,
        cfg.training_autoencoder.lat_dim,
        cfg.preprocessing.device
    )

    latent_features = ae_ds[1]
    time_tensor = time_info

    diff_model = tdf.train_diffusion(
        latent_features,
        time_tensor,
        cfg.training_diffusion.hidden_dim,
        cfg.training_diffusion.num_layers,
        cfg.training_diffusion.diffusion_steps,
        cfg.training_diffusion.n_epochs
    )


    # ------- Sample new data -------
    N, T, _ = latent_features.shape
    diff_steps = cfg.training_diffusion.diffusion_steps
    t = torch.linspace(0, 1, diff_steps, dtype=torch.float32, device=cfg.preprocessing.device)
    t = t.view(diff_steps, 1, 1).repeat(1, T, 1)
    samples = tdf.sample(
        t.repeat(N, 1, 1),
        latent_features.detach(),
        diff_model,
        time_tensor
    )

    # ------- Decode and post-process -------
    gen_output = ae_ds[0].decoder(samples)
    B, L, K = latent_features.shape
    synth_tensor = pce.convert_to_tensor(real_df1, gen_output, cfg.preprocessing.threshold, B, L)
    synth_table = pce.convert_to_table(real_df1, synth_tensor, cfg.preprocessing.threshold)
    real_table = pce.convert_to_table(real_df1, processed_data, cfg.preprocessing.threshold)

    # ------- Plot marginals Real vs Synthetic -------
    sd_flat = synth_table.reshape(B * L, K)
    pd_flat = real_table.reshape(B * L, K)
    parser = pce.DataFrameParser().fit(real_df1, cfg.preprocessing.threshold)
    col_names = parser.column_name()

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(col_names),
        figsize=(cfg.plotting.fig_width, cfg.plotting.fig_height)
    )
    for idx, ax in enumerate(axes):
        ax.hist(pd_flat[:, idx], bins=cfg.plotting.bins, alpha=0.5, label='Real')
        ax.hist(sd_flat[:, idx], bins=cfg.plotting.bins, alpha=0.5, label='Synth')
        ax.set_title(col_names[idx])
        ax.legend()

    plt.tight_layout()
    plt.savefig(cfg.plotting.output, dpi=cfg.plotting.dpi)
    plt.show()

if __name__ == '__main__':
    main()
