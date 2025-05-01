import torch
from src.utils import extract
import math

def no_latent_vali(model, x, features):
    seq = torch.randn_like(x)
    observation_mask = torch.zeros_like(x, device=model.device)
    observation_mask[:, : -model.prediction_length,:] = 1.0
    loss_mask = 1 - observation_mask
    for i in reversed(range(0, model.timesteps)):
        if not model.noise_observed:
            seq = observation_mask * x + seq * loss_mask
        seq = model.p_sample(seq, torch.full((observation_mask.shape[0],), i, device=model.device, dtype=torch.long),i,features,)
    return seq

def traditional_vali(model, x, features):
    seq = torch.randn_like(x)
    observation_mask = torch.zeros_like(x, device=model.device)
    observation_mask[:, : -model.prediction_length,:] = 1.0
    loss_mask = 1 - observation_mask
    t = torch.randint( 0, model.timesteps, (x.shape[0],), device=model.device).long()
    z_start, *_ = model.encoder(x, t=t, features=features)
    for i in reversed(range(0, model.timesteps)):
        if not model.noise_observed:
            seq = observation_mask * z_start + seq * loss_mask
        seq = model.p_sample(seq, torch.full((observation_mask.shape[0],), i, device=model.device, dtype=torch.long),i,features,)            
    outputs = model.decoder(seq,features)
    return outputs



def autoregressive_vali(model, x, features):
    """
    Simple autoregressive inference: generate S time‐steps in chunks of size `chunk_len`.
    """
    B, T, D = x.shape
    T = model.context_length
    S = model.prediction_length
    K = model.timesteps
    C = model.context_length
    chunk_len = math.ceil(S / K)
    device = x.device
    x[:, T:,:] = 0.0
    # encode x to latent buffer
    z_buf = torch.zeros(B, T+S, D, device=device)
    t = torch.randint(0, model.timesteps, (x.size(0),), device=device)
    z0 = model.encoder(x, t, features=features)[0]
    z_buf[:, :T, :] = z0[: , :T, :]  # [B, T, D]

    # 2) reverse‐diffuse chunk by chunk
    for k in range(K):
        start = k * chunk_len
        Lk = min(chunk_len, S - start)
        if Lk <= 0:
            break
        # context window and feature slice for this chunk
        window   = z_buf[:, start : start + T, :]                       # [B, T, D]
        feat_win = features[:, start : start + T + Lk, :] if features is not None else None  # [B, T+Lk, F]

        # initialize this chunk from Gaussian noise
        z_chunk = torch.randn(B, Lk, D, device=device)
        t_k = K - 1 - k
        for tau in reversed(range(t_k + 1)):
            t_cur = torch.full((B,), tau, dtype=torch.long, device=device)
            inp    = torch.cat([window, z_chunk], dim=1)                 # [B, T+Lk, D]
            eps    = model.denoiser(inp, t_cur, feat_win)                 # [B, T+Lk, D]        # [B, T+Lk, D]
            # compute the DDPM step for the **last Lk** positions
            alpha = extract(model.alphas, t_cur, z_chunk.shape)  # [B, Lk, D]
            sigma = torch.sqrt(1 - extract(model.alphas_cumprod, t_cur, z_chunk.shape))
            pred_noise = eps[:, -Lk:, :]                                        # [B, Lk, D]
            z_chunk = (z_chunk - sigma * pred_noise) / torch.sqrt(alpha)
        # write back the denoised chunk
        z_buf[:, T + start : T + start + Lk, :] = z_chunk
    # 3) decode the **entire** latent buffer and return only the future
    full_latents = z_buf[:, : T + S, :]
    outputs = model.decoder(full_latents, features)   # [B, T+S, D]
    return outputs