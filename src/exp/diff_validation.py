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
    with torch.no_grad():
        seq = torch.randn_like(x)
        observation_mask = torch.zeros_like(x, device=model.device)
        observation_mask[:, : -model.prediction_length,:] = 1.0
        loss_mask = 1 - observation_mask
        t =  torch.full((x.shape[0],), model.timesteps, dtype=torch.long, device=x.device)
        z_start, *_ = model.encoder(x, t=t, features=features)
        for i in reversed(range(0, model.timesteps)):
            if not model.noise_observed:
                seq = observation_mask * z_start + seq * loss_mask
            seq = model.p_sample(seq, torch.full((observation_mask.shape[0],), i, device=model.device, dtype=torch.long),i,features,)            
        outputs = model.decoder(seq,features)
    return outputs



# def autoregressive_vali(model, x, features):
#     """
#     Simple autoregressive inference: generate S time‐steps in chunks of size `chunk_len`.
#     """
#     B, T, D = x.shape
#     T = model.context_length
#     S = model.prediction_length
#     K = model.timesteps
#     C = model.context_length
#     chunk_len = math.ceil(S / K)
#     device = x.device
#     x[:, T:,:] = 0.0
#     # encode x to latent buffer
#     z_buf = torch.zeros(B, T+S, D, device=device)
#     t = torch.randint(0, model.timesteps, (x.size(0),), device=device)
#     z0 = model.encoder(x, t, features=features)[0]
#     z_buf[:, :T, :] = z0[: , :T, :]  # [B, T, D]

#     # 2) reverse‐diffuse chunk by chunk
#     for k in range(K):
#         start = k * chunk_len
#         Lk = min(chunk_len, S - start)
#         if Lk <= 0:
#             break
#         # context window and feature slice for this chunk
#         window   = z_buf[:, start : start + T, :]                       # [B, T, D]
#         feat_win = features[:, start : start + T + Lk, :] if features is not None else None  # [B, T+Lk, F]

#         # initialize this chunk from Gaussian noise
#         z_chunk = torch.randn(B, Lk, D, device=device)
#         t_k = K - 1 - k
#         for tau in reversed(range(t_k + 1)):
#             t_cur = torch.full((B,), tau, dtype=torch.long, device=device)
#             inp    = torch.cat([window, z_chunk], dim=1)                 # [B, T+Lk, D]
#             eps    = model.denoiser(inp, t_cur, feat_win)                 # [B, T+Lk, D]        # [B, T+Lk, D]
#             # compute the DDPM step for the **last Lk** positions
#             alpha = extract(model.alphas, t_cur, z_chunk.shape)  # [B, Lk, D]
#             sigma = torch.sqrt(1 - extract(model.alphas_cumprod, t_cur, z_chunk.shape))
#             pred_noise = eps[:, -Lk:, :]                                        # [B, Lk, D]
#             z_chunk = (z_chunk - sigma * pred_noise) / torch.sqrt(alpha)
#         # write back the denoised chunk
#         z_buf[:, T + start : T + start + Lk, :] = z_chunk
#     # 3) decode the **entire** latent buffer and return only the future
#     full_latents = z_buf[:, : T + S, :]
#     outputs = model.decoder(full_latents, features)   # [B, T+S, D]
#     return outputs


#@torch.jit.script
def autoregressive_vali(model, x_context, features=None):
    """
    AR sampling: x_context is [B, C, D], future is all zeros.
    Returns generated [B, S, D].
    """
    B, Ltot, D     = x_context.shape
    T, S, K        = model.context_length, model.prediction_length, model.timesteps
    device      = x_context.device
    chunk_len   = math.ceil(S / K)

    # 1) build full input with zero‐pad future
    x_in       = x_context
    t0         = torch.zeros(B, dtype=torch.long, device=device)
    z_buf      = model.encoder(x_in, t0, features=features)[0]
    with torch.no_grad():
    # 2) chunked reverse diffusion (same as above)
        for k in range(K):
            t_k = torch.full((B,), K-k-1, dtype=torch.long, device=device)
            pos = T + k*chunk_len
            start = k*chunk_len   # compute end‐of‐this‐trunk by clipping at the end of the future window
            end = min(T + S, pos + chunk_len)
            Lk  = end - pos
            if Lk <= 0:
                break
            chunk_pos = T + start
            noise = torch.randn_like(x_in)
            x_noisy = model.q_sample(x_in, t_k, noise)
            # 2a) initialize this chunk from pure noise
            z_k = model.encoder(x_noisy, t_k, features=features)[0]
            eps_pred       = model.denoiser(z_k, t_k, features)
            eps_chunk = eps_pred[:, pos:pos+Lk, :]         
            sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_k, noise.shape )
            alpha_t   = extract(model.alphas, t_k, eps_chunk.shape)
            betas_t = extract(model.betas, t_k, noise.shape)
            
            z_denoised   = sqrt_recip_alphas_t * (z_k - betas_t * eps_pred / alpha_t)
            x_hat = model.decoder(z_denoised, features)  # [B, Lk, D]
            x_in[:, chunk_pos:chunk_pos+Lk, :] = x_hat[:, pos:pos+Lk, :]
    # return only the forecast part:
    return x_in