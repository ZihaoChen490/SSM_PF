import torch
from src.utils.tools import extract
import math
from typing import Optional
from src.sampler.latent_guidance import LatentGuidance

def no_latent_vali(model, x, features):
    seq = torch.randn_like(x)
    observation_mask = torch.zeros_like(x, device=model.device)
    observation_mask[:, : -model.prediction_length,:] = 1.0
    for i in reversed(range(0, model.timesteps)):
        if not model.noise_observed:
            seq = observation_mask * x + seq * ( 1 - observation_mask)
        seq = model.p_sample(seq, torch.full((observation_mask.shape[0],), i, device=model.device, dtype=torch.long),i,features,)
    return seq


def cond_vali(
    model,
    x: torch.Tensor,
    features: Optional[torch.Tensor],
    guidance: Optional[LatentGuidance] = None
) -> torch.Tensor:
    device = x.device
    B = x.shape[0]
    # 1) get z_start = encoder(x, t=0)
    t0 = torch.zeros(B, dtype=torch.long, device=device)
    z_start, *_ = model.encoder(x, t=t0, features=features)
    if guidance is None:
        with torch.no_grad():
        # ─── original path ────────────────────────────────────────────────
        # pure noise + inject context
            seq = torch.randn_like(z_start, device=device)
            seq[:, : model.context_length, :] = z_start[:, : model.context_length, :]
            # reverse‐diffuse latent
            for i in reversed(range(model.timesteps)):
                ti = torch.full((B,), i, dtype=torch.long, device=device)
                seq = model.p_sample(seq, ti, i, features)
    else:
        # ─── guided path ──────────────────────────────────────────────────
        # build an observation‐mask that holds the context latent fixed
        obs_mask = torch.zeros_like(z_start, device=device)
        obs_mask[:, : model.context_length, :] = 1.0
        seq = guidance.guide(z_start, obs_mask, features, guidance.scale
        )
    # 3) decode the latent trajectory to data‐space
    outputs = model.decoder(seq, features)
    return outputs


def ar_vali(model, x_context, features=None, min_horizon=1):
    mode = getattr(model, "ar_mode", "fixed")
    if   mode == "fixed":
        return _ar_vali_fixed(model, x_context, features)
    elif mode == "random_chunk":
        return _ar_vali_random_chunk(model, x_context, features)
    elif mode == "varied_horizon":
        return _ar_vali_varied_horizon(model, x_context, features, min_horizon)
    else:
        raise ValueError(f"Unknown ar_mode={mode!r}")

def ar_vali(model, x_context, features=None, min_horizon=1):
    mode = getattr(model, "ar_mode", "fixed")
    if   mode == "fixed":
        return _ar_vali_fixed(model, x_context, features)
    elif mode == "random_chunk":
        return _ar_vali_random_chunk(model, x_context, features)
    elif mode == "varied_horizon":
        return _ar_vali_varied_horizon(model, x_context, features, min_horizon)
    else:
        raise ValueError(f"Unknown ar_mode={mode!r}")

def _ar_vali_fixed(model, x_context, features):
    import math, torch, torch.nn.functional as F

    B, Ltot, D = x_context.shape
    T, P, K    = model.context_length, model.prediction_length, model.timesteps
    chunk_len  = math.ceil(P / K)

    # mask out the future just like at train time
    x_mask = x_context.clone()
    x_mask[:, T:, :] = 0

    with torch.no_grad():
        # initial encoding to get latent
        t0 = torch.full((B,), K-1, dtype=torch.long, device=x_mask.device)
        z_curr = model.encoder(x_mask, t0, features)[0]  # [B, Ltot, D]
        x_in = x_mask.clone()

        for k in reversed(range(K)):
            t_k = torch.randint(0, K, (B,), dtype=torch.long, device=x_in.device)
            pos = T + k * chunk_len
            end = min(T + P, pos + chunk_len)
            Lk  = end - pos
            if Lk <= 0:
                continue

            # 1) Sample noise & q-sample
            noise   = torch.randn_like(z_curr)
            z_noisy = model.q_sample(z_curr, t_k, noise)

            # 2) Mask out beyond this chunk
            z_noisy[:, pos+Lk:, :] = 0

            # 3) Denoise
            eps_pred = model.denoiser(z_noisy, t_k, features)

            # 4) Reconstruct
            sqrt_r  = extract(model.sqrt_recip_alphas,           t_k, noise.shape)
            sqrt_om = extract(model.sqrt_one_minus_alphas_cumprod, t_k, noise.shape)
            beta    = extract(model.betas,                       t_k, noise.shape)
            z_clean = sqrt_r * (z_noisy - beta * eps_pred / sqrt_om)

            # 5) Write back
            z_curr[:, pos:pos+Lk, :] = z_clean[:, pos:pos+Lk, :]

            # 6) Decode chunk
            x_hat = model.decoder(z_clean, features)

            # === DEBUG PRINTS ===
            def stats(tensor, name):
                print(f"[Chunk {k:2d}] {name}: "
                      f"shape={tuple(tensor.shape)}, "
                      f"mean={tensor.mean().item():.4f}, "
                      f"std={tensor.std().item():.4f}, "
                      f"min={tensor.min().item():.4f}, "
                      f"max={tensor.max().item():.4f}")
            
            stats(z_curr,      "z_curr")
            stats(z_noisy,     "z_noisy")
            stats(eps_pred,    "eps_pred")
            stats(z_clean,     "z_clean")
            stats(x_hat[:, pos:pos+Lk, :], "x_hat_chunk")
            stats(x_in[:,  pos:pos+Lk, :], "x_true_chunk")
            print("-" * 80)

            # 7) Fill in x_in
            x_in[:, pos:pos+Lk, :] = x_hat[:, pos:pos+Lk, :]

        return x_in

def _ar_vali_fixed(self, x_context, feats):
    """
    AR “inference” mirroring _ar_step_fixed but without gradients:
    – operates in SSM feature space up to reparam into z
    – fills in x_in chunk by chunk
    """
    import math
    import torch

    B, Ltot, D = x_context.shape
    CTX, P, K  = self.context_length, self.prediction_length, self.timesteps
    dev        = x_context.device
    chunk_len  = math.ceil(P / K)

    # 0) initial mask
    x_mask = x_context.clone()
    x_mask[:, -P:, :] = 0

    # 1) compute masked features once
    t0       = torch.full((B,), K - 1, dtype=torch.long, device=dev)
    f_masked = self.encoder.main_backbone(x_mask, t0, features=feats)  # [B, Ltot, D_feat]
    f_curr   = f_masked.clone()

    # prepare output buffer
    x_in = x_mask.clone()
    full_shape   = f_masked.shape  

    with torch.no_grad():
        # 2) autoregressive loop over chunks
        for k in reversed(range(K)):
            # a) sample diffusion step
            t_k = torch.randint(0, K, (B,), dtype=torch.long, device=dev)

            # b) determine chunk boundaries
            pos = CTX + k * chunk_len
            end = min(CTX + P, pos + chunk_len)
            Lk  = end - pos
            if Lk <= 0:
                continue

            # c) forward-noise in feature space
            noise    = torch.randn_like(f_curr)
            f_noisy  = self.q_sample(f_curr, t_k, noise)
            f_noisy[:, pos + Lk :, :] = 0

            # d) denoise
            eps_pred = self.denoiser(f_noisy, t_k, features=feats)

            # e) invert to clean features (direct-to-f0 formula)
            sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_k, noise.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(
                self.sqrt_one_minus_alphas_cumprod, t_k, noise.shape
            )
            betas_t = extract(self.betas, t_k, noise.shape)
            f_clean = sqrt_recip_alphas_t * (
                f_noisy - betas_t * eps_pred / sqrt_one_minus_alphas_cumprod_t
            )

            # f) write back this chunk
            f_curr[:, pos : pos + Lk, :] = f_clean[:, pos : pos + Lk, :]

            z_curr, _, _, _, _ = self.ssm_to_latent(f_curr)
            x_hat = self.decoder(z_curr, feats)  # [B, Lk, D]
            # === DEBUG PRINTS ===
            # def stats(tensor, name):
            #     print(f"[Chunk {k:2d}] {name}: "
            #           f"shape={tuple(tensor.shape)}, "
            #           f"mean={tensor.mean().item():.4f}, "
            #           f"std={tensor.std().item():.4f}, "
            #           f"min={tensor.min().item():.4f}, "
            #           f"max={tensor.max().item():.4f}")
            
            # stats(f_noisy,      "f_noisy")
            # stats(z_curr,     "z_curr")
            # stats(eps_pred,    "eps_pred")
            # stats(f_clean,     "f_clean")
            # stats(x_hat[:, pos:pos+Lk, :], "x_hat_chunk")
            # stats(x_in[:,  pos:pos+Lk, :], "x_true_chunk")
            # print("-" * 80)
            # h) fill in prediction
            x_in[:, pos : pos + Lk, :] = x_hat[:, pos : pos + Lk, :]

    return x_in


# def _ar_vali_fixed(model, x_context, features):
#     B, Ltot, D = x_context.shape
#     T, P, K    = model.context_length, model.prediction_length, model.timesteps
#     x_in = x_context.clone()
#     chunk_len = math.ceil(P / K)

#     with torch.no_grad():
#         for k in range(K):
#             t_k = torch.full((B,), K - k - 1, dtype=torch.long, device=x_in.device)
#             z_0 = model.encoder(x_in, t_k, features=features)[0]

#             pos   = T + k * chunk_len
#             end   = min(T + S, pos + chunk_len)
#             Lk    = end - pos
#             if Lk <= 0:
#                 break

#             noise    = torch.randn_like(z_0)
#             z_noisy  = model.q_sample(z_0, t_k, noise)
#             eps_pred = model.denoiser(z_noisy, t_k, features)

#             sqrt_r = extract(model.sqrt_recip_alphas, t_k, noise.shape)
#             alpha  = extract(model.alphas,              t_k, noise[:,pos:pos+Lk].shape)
#             betas  = extract(model.betas,               t_k, noise.shape)

#             z_den = sqrt_r * (z_noisy - betas * eps_pred / alpha)
#             x_hat = model.decoder(z_den, features)

#             x_in[:, pos:pos+Lk, :] = x_hat[:, pos:pos+Lk, :]

#     return x_in


def _ar_vali_random_chunk(model, x_context, features):
    B, Ltot, D = x_context.shape
    T, S, K    = model.context_length, model.prediction_length, model.timesteps
    x_in = x_context.clone()
    chunk_len = math.ceil(S / K)

    with torch.no_grad():
        for k in range(K):
            t_k = torch.randint(0, K, (B,), device=x_in.device)
            z_0 = model.encoder(x_in, t_k, features=features)[0]

            pos   = T + k * chunk_len
            end   = min(T + S, pos + chunk_len)
            Lk    = end - pos
            if Lk <= 0:
                break

            noise    = torch.randn_like(z_0) * 0.01
            z_noisy  = model.q_sample(z_0, t_k, noise)
            eps_pred = model.denoiser(z_noisy, t_k, features)

            sqrt_r = extract(model.sqrt_recip_alphas, t_k, noise.shape)
            alpha  = extract(model.alphas,              t_k, noise[:,pos:pos+Lk].shape)
            betas  = extract(model.betas,               t_k, noise.shape)

            z_den = sqrt_r * (z_noisy - betas * eps_pred / alpha)
            x_hat = model.decoder(z_den, features)

            x_in[:, pos:pos+Lk, :] = x_hat[:, pos:pos+Lk, :]

    return x_in

def _ar_vali_varied_horizon(model, x_context, features, min_horizon):
    B, Ltot, D = x_context.shape
    T, S_max, K= model.context_length, model.prediction_length, model.timesteps

    # sample a random horizon P_rand
    P_rand = torch.randint(min_horizon, S_max + 1, (1,)).item()
    chunk_len = math.ceil(P_rand / K)

    x_in = x_context.clone()
    with torch.no_grad():
        for k in range(K):
            t_k = torch.randint(0, K, (B,), device=x_in.device)
            z_0 = model.encoder(x_in, t_k, features=features)[0]

            pos   = T + k * chunk_len
            end   = min(T + P_rand, pos + chunk_len)
            Lk    = end - pos
            if Lk <= 0:
                break

            noise    = torch.randn_like(z_0)
            z_noisy  = model.q_sample(z_0, t_k, noise)
            eps_pred = model.denoiser(z_noisy, t_k, features)

            sqrt_r = extract(model.sqrt_recip_alphas, t_k, noise.shape)
            alpha  = extract(model.alphas,              t_k, noise[:,pos:pos+Lk].shape)
            betas  = extract(model.betas,               t_k, noise.shape)

            z_den = sqrt_r * (z_noisy - betas * eps_pred / alpha)
            x_hat = model.decoder(z_den, features)

            x_in[:, pos:pos+Lk, :] = x_hat[:, pos:pos+Lk, :]

    return x_in

# def ar_vali(model, x_context, features=None):
#     """
#     AR sampling: x_context is [B, C, D], future is all zeros.
#     Returns generated [B, S, D].
#     """
#     B, Ltot, D     = x_context.shape
#     T, S, K        = model.context_length, model.prediction_length, model.timesteps
#     x_in       = x_context
#     device      = x_context.device
#     with torch.no_grad():
#         chunk_len   = math.ceil(S / K)
#         # 1) build full input with zero‐pad future
#         t0         = torch.full((B,),model.timesteps - 1, dtype=torch.long, device=device)
#         #t0  = torch.zeros(x_in.shape[0], dtype=torch.long, device=x_in.device)
#         #z_0      = model.encoder(x_in, t0, features=features)[0]
#         # 2) chunked reverse diffusion (same as above)
#         for k in range(K):
#             #t_k = torch.full((B,), K-k-1, dtype=torch.long, device=device)
#             t_k = torch.randint(0, model.timesteps, (B,), device=device)

#             z_0 = model.encoder(x_in, t_k, features=features)[0]
#             pos = T + k*chunk_len
#             start = k*chunk_len   # compute end‐of‐this‐trunk by clipping at the end of the future window
#             end = min(T + S, pos + chunk_len)
#             Lk  = end - pos
#             if Lk <= 0:
#                 break
#             chunk_pos = T + start
#             noise = torch.randn_like(z_0)
#             z_noisy_k = model.q_sample(z_0, t_k, noise)
#             # 2a) initialize this chunk from pure noise
#             eps_pred_K       = model.denoiser(z_noisy_k, t_k, features)
#             eps_chunk = eps_pred_K[:, pos:pos+Lk, :]         
#             sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_k, noise.shape )
#             alpha_t   = extract(model.alphas, t_k, eps_chunk.shape)
#             betas_t = extract(model.betas, t_k, noise.shape)
            
#             z_denoised_K   = sqrt_recip_alphas_t * (z_noisy_k - betas_t * eps_pred_K / alpha_t)
#             x_hat = model.decoder(z_denoised_K, features)  # [B, Lk, D]
#             x_in[:, chunk_pos:chunk_pos+Lk, :] = x_hat[:, pos:pos+Lk, :]
#     # return only the forecast part:
#     return x_in

def no_latent_ar(model, x_context, features) -> torch.Tensor:
    """
    Chunked, autoregressive DDPM sampling in data space (no encoder).
    
    Args:
      model: your god_dynamight/ExpDynamight instance
      x_context: [B, T+S, D] tensor where the first T are the true context
                 and the last S positions should be zero-padded.
      features: optional conditioning [B, T+S, F]
    
    Returns:
      [B, S, D] the generated future window.
    """
    B, Ltot, D = x_context.shape
    T, S, K    = model.context_length, model.prediction_length, model.timesteps
    device     = x_context.device

    # how many future points per diffusion chunk
    chunk_len = math.ceil(S / K)

    # we'll keep a running “best guess” in x_cur
    x_cur = x_context.clone()

    with torch.no_grad():
        for k in range(K):
            t_k = K - 1 - k
            start = k * chunk_len
            end   = min(S, (k + 1) * chunk_len)
            if start >= end:
                break

            # 1) fill in fresh noise in this chunk
            noisy = x_cur.clone()
            noise  = torch.randn((B, end - start, D), device=device)
            noisy[:, T + start : T + end, :] = noise

            # 2) run one reverse‐diffusion step at time t_k
            t_vec = torch.full((B,), t_k, dtype=torch.long, device=device)
            denoised = model.p_sample(
                noisy,
                t_vec,
                t_k,
                features
            )

            # 3) extract and write back just that chunk
            x_cur[:, T + start : T + end, :] = denoised[:, T + start : T + end, :]

    # return only the generated future
    return x_cur[:, T:, :]


# # #@torch.jit.script
# def ar_vali(model, x_context, features=None):
#     """
#     AR sampling: x_context is [B, C, D], future is all zeros.
#     Returns generated [B, S, D].
#     """
#     B, Ltot, D     = x_context.shape
#     T, S, K        = model.context_length, model.prediction_length, model.timesteps
#     device      = x_context.device
#     chunk_len   = math.ceil(S / K)

#     # 1) build full input with zero‐pad future
#     x_in       = x_context
#     #t0         = torch.full((B,),model.timesteps - 1, dtype=torch.long, device=device)
    
#     with torch.no_grad():
#     # 2) chunked reverse diffusion (same as above)
#         for k in range(K):
#             t_k = torch.full((B,), K-k-1, dtype=torch.long, device=device)
#             z_0      = model.encoder(x_in, t_k, features=features)[0]
#             pos = T + k*chunk_len
#             start = k*chunk_len   # compute end‐of‐this‐trunk by clipping at the end of the future window
#             end = min(T + S, pos + chunk_len)
#             Lk  = end - pos
#             if Lk <= 0:
#                 break
#             chunk_pos = T + start
#             noise = torch.randn_like(z_0)
#             z_noisy_k = model.q_sample(z_0, t_k, noise)
#             # 2a) initialize this chunk from pure noise
#             eps_pred       = model.denoiser(z_noisy_k, t_k, features)
#             eps_chunk = eps_pred[:, pos:pos+Lk, :]         
#             sqrt_recip_alphas_t = extract(model.sqrt_recip_alphas, t_k, noise.shape )
#             alpha_t   = extract(model.alphas, t_k, eps_chunk.shape)
#             betas_t = extract(model.betas, t_k, noise.shape)
            
#             z_denoised_K   = sqrt_recip_alphas_t * (z_noisy_k - betas_t * eps_pred / alpha_t)
#             x_hat = model.decoder(z_denoised_K, features)  # [B, Lk, D]
#             x_in[:, chunk_pos:chunk_pos+Lk, :] = x_hat[:, pos:pos+Lk, :]
#     # return only the forecast part:
#     return x_in