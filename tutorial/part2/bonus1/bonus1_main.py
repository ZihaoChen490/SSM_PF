#!/usr/bin/env python3
"""
Bonus Question 1: HMC with invertible flows and differentiable resampling

This script implements:
(a) PF-PF(EDH) + PMMH for parameter estimation
(b) OT-DPF + HMC/NUTS for parameter estimation
(c) Comparison and analysis

Reuses existing implementations:
- EDH flow from part1/2_deterministic_kernel_flows
- OT resampling from part2/2_differentiable_pf
"""

import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import pandas as pd
import time
import matplotlib.pyplot as plt
from typing import Tuple, Optional

# Add paths for imports
SCRIPT_DIR = Path(__file__).resolve().parent
PART2_DPF_DIR = SCRIPT_DIR.parent / "2_differentiable_pf"

sys.path.insert(0, str(PART2_DPF_DIR))

# Import existing implementations directly
from differentiable_pf import sinkhorn_resample_tf, _normalize_log_weights

tfd = tfp.distributions


def enable_gpu_if_available() -> None:
    """Enable GPU if available (and set memory growth)."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
        print(f"Using GPU: {[gpu.name for gpu in gpus]}")
    else:
        print("GPU not available; running on CPU.")


# ============================================================================
# Nonlinear SSM Model (Andrieu-Doucet-Holenstein Sec 3.1, Eqs 14-15)
# ============================================================================

def f_transition(x_prev: tf.Tensor, t: tf.Tensor) -> tf.Tensor:
    """Transition function: X_n = X_{n-1}/2 + 25*X_{n-1}/(1+X_{n-1}^2) + 8*cos(1.2*n)"""
    t_float = tf.cast(t, x_prev.dtype)
    return (0.5 * x_prev
            + 25.0 * x_prev / (1.0 + tf.square(x_prev))
            + 8.0 * tf.cos(1.2 * t_float))


def h_observation(x: tf.Tensor) -> tf.Tensor:
    """Observation function: Y_n = X_n^2/20"""
    return tf.square(x) / 20.0


def log_p_transition(x: tf.Tensor, x_prev: tf.Tensor, sigma_v: tf.Tensor, t: tf.Tensor) -> tf.Tensor:
    """Log p(x_n | x_{n-1}, sigma_v)"""
    mu = f_transition(x_prev, t)
    return tfd.Normal(loc=mu, scale=sigma_v).log_prob(x)


def log_p_observation(y: tf.Tensor, x: tf.Tensor, sigma_w: tf.Tensor) -> tf.Tensor:
    """Log p(y_n | x_n, sigma_w)"""
    mu = h_observation(x)
    return tfd.Normal(loc=mu, scale=sigma_w).log_prob(y)


def generate_data(T: int, sigma_v: float = 10.0, sigma_w: float = 1.0, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic data from the nonlinear SSM."""
    np.random.seed(seed)
    x_true = np.zeros(T)
    y = np.zeros(T)
    
    # Initial state: X_1 ~ N(0, 5)
    x_true[0] = np.sqrt(5.0) * np.random.randn()
    y[0] = h_observation(tf.constant(x_true[0])).numpy() + sigma_w * np.random.randn()
    
    for t in range(1, T):
        mu = f_transition(tf.constant(x_true[t-1]), tf.constant(float(t+1))).numpy()
        x_true[t] = mu + sigma_v * np.random.randn()
        y[t] = h_observation(tf.constant(x_true[t])).numpy() + sigma_w * np.random.randn()
    
    return x_true, y


def log_prior_sigma(sigma: tf.Tensor, a: float = 0.01, b: float = 0.01) -> tf.Tensor:
    """Log prior for sigma (Inverse Gamma on sigma^2)."""
    s2 = tf.square(sigma)
    ig = tfd.InverseGamma(concentration=a, scale=b)
    return ig.log_prob(s2) + tf.math.log(2.0 * sigma + 1e-12)


# ============================================================================
# EDH Flow Map (simplified version for 1D case)
# ============================================================================

def edh_flow_map_1d(x_pred: tf.Tensor, y_t: tf.Tensor, sigma_w: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    EDH flow map for 1D case: affine invertible transformation.
    
    Linearizes h(x) = x^2/20 at particle cloud mean.
    """
    dtype = x_pred.dtype
    eps = tf.constant(1e-9, dtype=dtype)
    
    # Prior moments
    m0 = tf.reduce_mean(x_pred)
    P0 = tf.math.reduce_variance(x_pred) + eps
    
    # Linearize h(x) = x^2/20 at m0: h(x) ≈ h(m0) + H*(x-m0)
    H = m0 / tf.constant(10.0, dtype=dtype)  # dh/dx = x/10
    c = h_observation(m0) - H * m0
    
    # Linear-Gaussian update
    R = tf.square(sigma_w) + eps
    S = tf.square(H) * P0 + R
    K = P0 * H / S
    
    m1 = m0 + K * (y_t - (H * m0 + c))
    P1 = (1.0 - K * H) * P0 + eps
    
    # Affine map
    a = tf.sqrt(P1 / P0)
    x_flow = m1 + a * (x_pred - m0)
    
    return x_flow, m1, P1


# ============================================================================
# (a) PF-PF(EDH) + PMMH
# ============================================================================

def systematic_resample(weights: tf.Tensor, seed: Optional[int] = None) -> tf.Tensor:
    """Systematic resampling."""
    N = tf.shape(weights)[0]
    dtype = weights.dtype
    
    if seed is None:
        u0 = tf.random.uniform([], 0., 1., dtype=dtype)
    else:
        u0 = tf.random.stateless_uniform([], seed=[seed, 12345], minval=0., maxval=1., dtype=dtype)
    
    positions = (u0 + tf.cast(tf.range(N), dtype)) / tf.cast(N, dtype)
    cdf = tf.cumsum(weights)
    idx = tf.searchsorted(cdf, positions, side="right")
    idx = tf.clip_by_value(idx, 0, N - 1)
    return tf.cast(idx, tf.int32)


def ess_from_logw(logw_norm: tf.Tensor) -> tf.Tensor:
    """Compute ESS from normalized log weights."""
    w = tf.exp(logw_norm)
    return 1.0 / tf.reduce_sum(tf.square(w))


def pfpf_edh_loglik(y: tf.Tensor,
                    sigma_v: tf.Tensor,
                    sigma_w: tf.Tensor,
                    N: int = 2000,
                    ess_min_ratio: float = 0.5,
                    seed: int = 0) -> tf.Tensor:
    """
    PF-PF(EDH) log-likelihood estimator using discrete resampling.
    """
    dtype = tf.float32
    T = tf.shape(y)[0]
    Np = tf.constant(N, tf.int32)
    
    # Initialize
    tf.random.set_seed(seed)
    x = tfd.Normal(0., tf.sqrt(tf.constant(5., dtype=dtype))).sample([Np])
    logw = tf.zeros([Np], dtype=dtype)
    loglik = tf.constant(0., dtype=dtype)
    ess_min = tf.cast(Np, dtype) * tf.constant(ess_min_ratio, dtype=dtype)
    
    for t in range(int(T.numpy())):
        t_int = tf.constant(t, dtype=tf.int32)
        
        # Normalize and check ESS
        logw_norm = _normalize_log_weights(logw)
        ess = ess_from_logw(logw_norm)
        w_norm = tf.exp(logw_norm)
        
        # Resample if needed
        do_resample = ess < ess_min
        
        if do_resample.numpy():
            idx = systematic_resample(w_norm, seed=int(seed + 999 + t))
            x = tf.gather(x, idx)
            logw = tf.zeros_like(logw)
        
        # Propagate
        eps_v = tf.random.normal([Np], dtype=dtype)
        mu = f_transition(x, tf.cast(t + 1, dtype))
        x_pred = mu + sigma_v * eps_v
        
        # EDH flow map
        x_prop, m1, P1 = edh_flow_map_1d(x_pred, y[t], sigma_w)
        
        # Importance weights
        log_inc = (
            log_p_observation(y[t], x_prop, sigma_w)
            + log_p_transition(x_prop, x, sigma_v, tf.cast(t + 1, dtype))
            - tfd.Normal(loc=m1, scale=tf.sqrt(P1)).log_prob(x_prop)
        )
        
        logw = logw + log_inc
        logw_norm = _normalize_log_weights(logw)
        logZ = tf.reduce_logsumexp(logw)
        loglik = loglik + (logZ - tf.math.log(tf.cast(Np, dtype=dtype)))
        
        x = x_prop
    
    return loglik


def pfpf_edh_run(y: tf.Tensor,
                 sigma_v: tf.Tensor,
                 sigma_w: tf.Tensor,
                 N: int = 2000,
                 ess_min_ratio: float = 0.5,
                 seed: int = 0) -> Tuple[float, float]:
    """Run PF-PF(EDH) once and return mean ESS and runtime."""
    dtype = tf.float32
    T = tf.shape(y)[0]
    Np = tf.constant(N, tf.int32)

    tf.random.set_seed(seed)
    x = tfd.Normal(0., tf.sqrt(tf.constant(5., dtype=dtype))).sample([Np])
    logw = tf.zeros([Np], dtype=dtype)
    ess_min = tf.cast(Np, dtype) * tf.constant(ess_min_ratio, dtype=dtype)
    ess_list = []

    start_time = time.time()
    for t in range(int(T.numpy())):
        logw_norm = _normalize_log_weights(logw)
        ess = ess_from_logw(logw_norm)
        w_norm = tf.exp(logw_norm)
        ess_list.append(float(ess.numpy()))

        if (ess < ess_min).numpy():
            idx = systematic_resample(w_norm, seed=int(seed + 999 + t))
            x = tf.gather(x, idx)
            logw = tf.zeros_like(logw)

        eps_v = tf.random.normal([Np], dtype=dtype)
        mu = f_transition(x, tf.cast(t + 1, dtype))
        x_pred = mu + sigma_v * eps_v

        x_prop, m1, P1 = edh_flow_map_1d(x_pred, y[t], sigma_w)
        log_inc = (
            log_p_observation(y[t], x_prop, sigma_w)
            + log_p_transition(x_prop, x, sigma_v, tf.cast(t + 1, dtype))
            - tfd.Normal(loc=m1, scale=tf.sqrt(P1)).log_prob(x_prop)
        )
        logw = logw + log_inc
        x = x_prop

    runtime = time.time() - start_time
    return float(np.mean(ess_list)), runtime


def pfpf_edh_filter_rmse(y: tf.Tensor,
                         x_true: np.ndarray,
                         sigma_v: tf.Tensor,
                         sigma_w: tf.Tensor,
                         N: int = 1000,
                         ess_min_ratio: float = 0.5,
                         seed: int = 0) -> float:
    """Compute state RMSE for PF-PF(EDH) with given parameters."""
    dtype = tf.float32
    T = tf.shape(y)[0]
    Np = tf.constant(N, tf.int32)

    tf.random.set_seed(seed)
    x = tfd.Normal(0., tf.sqrt(tf.constant(5., dtype=dtype))).sample([Np])
    logw = tf.zeros([Np], dtype=dtype)
    ess_min = tf.cast(Np, dtype) * tf.constant(ess_min_ratio, dtype=dtype)
    est = []

    for t in range(int(T.numpy())):
        logw_norm = _normalize_log_weights(logw)
        ess = ess_from_logw(logw_norm)
        w_norm = tf.exp(logw_norm)

        if (ess < ess_min).numpy():
            idx = systematic_resample(w_norm, seed=int(seed + 999 + t))
            x = tf.gather(x, idx)
            logw = tf.zeros_like(logw)
            w_norm = tf.exp(_normalize_log_weights(logw))

        eps_v = tf.random.normal([Np], dtype=dtype)
        mu = f_transition(x, tf.cast(t + 1, dtype))
        x_pred = mu + sigma_v * eps_v

        x_prop, m1, P1 = edh_flow_map_1d(x_pred, y[t], sigma_w)
        log_inc = (
            log_p_observation(y[t], x_prop, sigma_w)
            + log_p_transition(x_prop, x, sigma_v, tf.cast(t + 1, dtype))
            - tfd.Normal(loc=m1, scale=tf.sqrt(P1)).log_prob(x_prop)
        )
        logw = logw + log_inc
        logw_norm = _normalize_log_weights(logw)
        w_norm = tf.exp(logw_norm)
        est_t = tf.reduce_sum(w_norm * x_prop)
        est.append(float(est_t.numpy()))
        x = x_prop

    est = np.asarray(est)
    return float(np.sqrt(np.mean((est - x_true) ** 2)))


def pmmh_run(y: tf.Tensor,
             n_iters: int = 2000,
             N_particles: int = 2000,
             step_logsig_v: float = 0.15,
             step_logsig_w: float = 0.08,
             seed: int = 0) -> Tuple[np.ndarray, float, float]:
    """Random-walk PMMH on log(sigma_v), log(sigma_w)."""
    dtype = tf.float32
    logsig = tf.Variable(tf.math.log(tf.constant([10., 10.], dtype=dtype)))
    
    def theta_from_logsig(ls):
        return tf.exp(ls)[0], tf.exp(ls)[1]
    
    sigma_v, sigma_w = theta_from_logsig(logsig)
    cur_loglik = pfpf_edh_loglik(y, sigma_v, sigma_w, N=N_particles, seed=seed)
    cur_logpost = cur_loglik + log_prior_sigma(sigma_v) + log_prior_sigma(sigma_w)
    
    samples = []
    accepts = 0
    start_time = time.time()
    
    for i in range(n_iters):
        eps = tf.random.stateless_normal([2], seed=[seed + 7, i], dtype=dtype)
        prop_logsig = logsig + tf.constant([step_logsig_v, step_logsig_w], dtype=dtype) * eps
        prop_sigma_v, prop_sigma_w = theta_from_logsig(prop_logsig)
        
        prop_loglik = pfpf_edh_loglik(y, prop_sigma_v, prop_sigma_w, N=N_particles, seed=seed + 10000 + i)
        prop_logpost = prop_loglik + log_prior_sigma(prop_sigma_v) + log_prior_sigma(prop_sigma_w)
        
        loga = prop_logpost - cur_logpost
        u = tf.random.stateless_uniform([], seed=[seed + 9, i], dtype=dtype)
        if tf.math.log(u) < loga:
            logsig.assign(prop_logsig)
            sigma_v, sigma_w = prop_sigma_v, prop_sigma_w
            cur_loglik, cur_logpost = prop_loglik, prop_logpost
            accepts += 1
        
        samples.append([float(sigma_v.numpy()), float(sigma_w.numpy()), float(cur_loglik.numpy())])
    
    runtime = time.time() - start_time
    return np.array(samples), accepts / float(n_iters), runtime


# ============================================================================
# (b) OT-DPF + HMC/NUTS
# ============================================================================

def ot_dpf_loglik_deterministic(y: tf.Tensor,
                                sigma_v: tf.Tensor,
                                sigma_w: tf.Tensor,
                                base_noise_v: tf.Tensor,
                                base_noise_x1: tf.Tensor,
                                N: int = 256,
                                epsilon_ot: float = 0.5,
                                sinkhorn_iters: int = 30,
                                ess_min_ratio: float = 0.5) -> tf.Tensor:
    """
    Deterministic (given base noises) differentiable PF loglik using OT resampling.
    Reuses sinkhorn_resample_tf from differentiable_pf.py
    """
    dtype = tf.float32
    T = int(tf.shape(y)[0].numpy())
    Np = tf.constant(N, tf.int32)
    
    # Initialize
    x = tf.sqrt(tf.constant(5., dtype=dtype)) * base_noise_x1
    logw = tf.zeros([Np], dtype=dtype)
    loglik = tf.constant(0., dtype=dtype)
    ess_min = tf.cast(Np, dtype) * tf.constant(ess_min_ratio, dtype=dtype)
    
    for t in range(T):
        # Normalize and check ESS
        logw_norm = _normalize_log_weights(logw)
        w_norm = tf.exp(logw_norm)
        ess = 1.0 / tf.reduce_sum(tf.square(w_norm))
        
        # OT resample if ESS low (reuse existing function)
        if ess < ess_min:
            x_expanded = tf.expand_dims(x, -1)  # [N, 1]
            x_rs, _ = sinkhorn_resample_tf(
                x_expanded, logw_norm, epsilon=epsilon_ot, n_iterations=sinkhorn_iters
            )
            x = tf.squeeze(x_rs, axis=-1)
            logw = tf.zeros_like(logw)
        
        # Propagate using fixed base noise
        mu = f_transition(x, tf.cast(t + 1, dtype))
        x = mu + sigma_v * base_noise_v[t]
        
        # Bootstrap weights
        logw = logw + log_p_observation(y[t], x, sigma_w)
        
        # Loglik increment
        logZ = tf.reduce_logsumexp(logw)
        loglik = loglik + (logZ - tf.math.log(tf.cast(Np, dtype=dtype)))
    
    return loglik


def run_nuts_ot_dpf(y: tf.Tensor,
                    num_results: int = 1000,
                    num_burnin: int = 500,
                    N_particles: int = 256,
                    epsilon_ot: float = 0.5,
                    sinkhorn_iters: int = 30,
                    seed: int = 0,
                    profile_steps: int = 0,
                    step_size: float = 0.01) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """NUTS sampler on approximate posterior using OT-DPF."""
    dtype = tf.float32
    T = tf.shape(y)[0]
    
    # Fixed base noises (CRN)
    base_noise_v = tf.random.stateless_normal([T, N_particles], seed=[seed, 111], dtype=dtype)
    base_noise_x1 = tf.random.stateless_normal([N_particles], seed=[seed, 222], dtype=dtype)
    
    def target_log_prob_fn(logsig):
        sigma = tf.exp(logsig)
        sigma_v, sigma_w = sigma[0], sigma[1]
        ll = ot_dpf_loglik_deterministic(
            y, sigma_v, sigma_w, base_noise_v, base_noise_x1,
            N=N_particles, epsilon_ot=epsilon_ot, sinkhorn_iters=sinkhorn_iters
        )
        lp = log_prior_sigma(sigma_v) + log_prior_sigma(sigma_w)
        return ll + lp
    
    init_state = tf.math.log(tf.constant([10., 10.], dtype=dtype))
    
    nuts = tfp.mcmc.NoUTurnSampler(target_log_prob_fn=target_log_prob_fn, step_size=step_size)
    nuts = tfp.mcmc.DualAveragingStepSizeAdaptation(
        inner_kernel=nuts,
        num_adaptation_steps=int(0.8 * num_burnin),
        target_accept_prob=0.75
    )
    
    def run_chain():
        return tfp.mcmc.sample_chain(
            num_results=num_results,
            num_burnin_steps=num_burnin,
            current_state=init_state,
            kernel=nuts,
            trace_fn=lambda cs, kr: kr.inner_results.is_accepted
        )

    if profile_steps > 0:
        start_profile = time.time()
        _ = tfp.mcmc.sample_chain(
            num_results=profile_steps,
            num_burnin_steps=0,
            current_state=init_state,
            kernel=nuts,
            trace_fn=lambda cs, kr: kr.inner_results.is_accepted
        )
        profile_time = time.time() - start_profile
        per_step = profile_time / float(profile_steps)
        print(f"  [profile] HMC/NUTS ~ {per_step:.3f}s per step over {profile_steps} steps")
    
    start_time = time.time()
    states, is_acc = run_chain()
    runtime = time.time() - start_time
    
    sigmas = tf.exp(states).numpy()
    accept_rate = float(tf.reduce_mean(tf.cast(is_acc, tf.float32)).numpy())
    ess = tfp.mcmc.effective_sample_size(sigmas).numpy()
    
    return sigmas, accept_rate, ess, runtime


# ============================================================================
# Comparison and Results
# ============================================================================

def compute_ess(samples: np.ndarray) -> np.ndarray:
    """Compute ESS for each parameter."""
    return tfp.mcmc.effective_sample_size(samples).numpy()


def compute_posterior_stats(samples: np.ndarray) -> dict:
    """Compute posterior statistics."""
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0)
    ci_lower = np.percentile(samples, 2.5, axis=0)
    ci_upper = np.percentile(samples, 97.5, axis=0)
    return {"mean": mean, "std": std, "ci_lower": ci_lower, "ci_upper": ci_upper}


def compare_methods(y: tf.Tensor,
                   x_true: np.ndarray,
                   true_sigma_v: float = 10.0,
                   true_sigma_w: float = 1.0,
                   n_pmmh_iters: int = 2000,
                   n_hmc_results: int = 1000,
                   n_hmc_burnin: int = 500,
                   save_dir: Path = None) -> pd.DataFrame:
    """Compare Li (PF-PF EDH), PMMH, and HMC/NUTS methods."""
    print("=" * 70)
    print("Comparing Li vs PMMH vs HMC/NUTS")
    print("=" * 70)
    print(f"True parameters: sigma_v={true_sigma_v:.2f}, sigma_w={true_sigma_w:.2f}")
    print()
    
    results = {}

    # Li (PF-PF EDH) baseline
    print("Running Li invertible PF-PF(EDH)...")
    li_ess, li_time = pfpf_edh_run(
        y, tf.constant(true_sigma_v, dtype=tf.float32),
        tf.constant(true_sigma_w, dtype=tf.float32),
        N=1000, seed=0
    )
    li_rmse = pfpf_edh_filter_rmse(
        y, x_true, tf.constant(true_sigma_v, dtype=tf.float32),
        tf.constant(true_sigma_w, dtype=tf.float32),
        N=500, seed=0
    )
    results["Li_Invertible"] = {
        "acceptance": np.nan,
        "ess_sigma_v": float(li_ess),
        "ess_sigma_w": float(li_ess),
        "ess_per_sec_sigma_v": float(li_ess / li_time),
        "ess_per_sec_sigma_w": float(li_ess / li_time),
        "runtime_s": li_time,
        "mean_sigma_v": float(true_sigma_v),
        "mean_sigma_w": float(true_sigma_w),
        "std_sigma_v": 0.0,
        "std_sigma_w": 0.0,
        "rmse_state": float(li_rmse),
    }
    print(f"  ESS (avg): {li_ess:.1f}")
    print(f"  Runtime: {li_time:.2f} s")
    print()
    
    # PMMH
    print("Running PMMH...")
    pmmh_samples, pmmh_acc, pmmh_time = pmmh_run(
        y, n_iters=n_pmmh_iters, N_particles=500, seed=0
    )
    pmmh_sigmas = pmmh_samples[:, :2]
    pmmh_ess = compute_ess(pmmh_sigmas)
    pmmh_stats = compute_posterior_stats(pmmh_sigmas)
    
    pmmh_rmse = pfpf_edh_filter_rmse(
        y, x_true, tf.constant(pmmh_stats["mean"][0], dtype=tf.float32),
        tf.constant(pmmh_stats["mean"][1], dtype=tf.float32),
        N=500, seed=1
    )
    results["PMMH"] = {
        "acceptance": pmmh_acc,
        "ess_sigma_v": float(pmmh_ess[0]),
        "ess_sigma_w": float(pmmh_ess[1]),
        "ess_per_sec_sigma_v": float(pmmh_ess[0] / pmmh_time),
        "ess_per_sec_sigma_w": float(pmmh_ess[1] / pmmh_time),
        "runtime_s": pmmh_time,
        "mean_sigma_v": float(pmmh_stats["mean"][0]),
        "mean_sigma_w": float(pmmh_stats["mean"][1]),
        "std_sigma_v": float(pmmh_stats["std"][0]),
        "std_sigma_w": float(pmmh_stats["std"][1]),
        "rmse_state": float(pmmh_rmse),
    }
    
    print(f"  Acceptance: {pmmh_acc:.3f}")
    print(f"  ESS (sigma_v, sigma_w): ({pmmh_ess[0]:.1f}, {pmmh_ess[1]:.1f})")
    print(f"  Runtime: {pmmh_time:.2f} s")
    print()
    
    # HMC/NUTS
    print("Running HMC/NUTS with OT-DPF...")
    hmc_sigmas, hmc_acc, hmc_ess, hmc_time = run_nuts_ot_dpf(
        y, num_results=n_hmc_results, num_burnin=n_hmc_burnin,
        N_particles=50, epsilon_ot=0.3, sinkhorn_iters=5, seed=1,
        profile_steps=1, step_size=0.2
    )
    hmc_stats = compute_posterior_stats(hmc_sigmas)
    
    hmc_rmse = pfpf_edh_filter_rmse(
        y, x_true, tf.constant(hmc_stats["mean"][0], dtype=tf.float32),
        tf.constant(hmc_stats["mean"][1], dtype=tf.float32),
        N=500, seed=2
    )
    results["HMC_NUTS"] = {
        "acceptance": hmc_acc,
        "ess_sigma_v": float(hmc_ess[0]),
        "ess_sigma_w": float(hmc_ess[1]),
        "ess_per_sec_sigma_v": float(hmc_ess[0] / hmc_time),
        "ess_per_sec_sigma_w": float(hmc_ess[1] / hmc_time),
        "runtime_s": hmc_time,
        "mean_sigma_v": float(hmc_stats["mean"][0]),
        "mean_sigma_w": float(hmc_stats["mean"][1]),
        "std_sigma_v": float(hmc_stats["std"][0]),
        "std_sigma_w": float(hmc_stats["std"][1]),
        "rmse_state": float(hmc_rmse),
    }
    
    print(f"  Acceptance: {hmc_acc:.3f}")
    print(f"  ESS (sigma_v, sigma_w): ({hmc_ess[0]:.1f}, {hmc_ess[1]:.1f})")
    print(f"  Runtime: {hmc_time:.2f} s")
    print()
    
    # Create DataFrame
    df = pd.DataFrame(results).T
    df = df.round(4)
    
    # Save CSV
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        csv_path = save_dir / "pmmh_vs_hmc_comparison.csv"
        df.to_csv(csv_path)
        print(f"Saved comparison table to: {csv_path}")
    
    return df


def plot_tree_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    """Draw a simple tree comparison diagram for PMMH vs HMC/NUTS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.axis("off")

    ax.text(0.5, 0.9, "Parameter Inference", ha="center", va="center",
            fontsize=12, fontweight="bold")
    ax.plot([0.5, 0.5], [0.85, 0.75], color="black", lw=1.2)

    ax.text(0.25, 0.7, "PF-PF(EDH)\n+ PMMH", ha="center", va="center",
            fontsize=11, fontweight="bold")
    ax.text(0.75, 0.7, "OT-DPF\n+ HMC/NUTS", ha="center", va="center",
            fontsize=11, fontweight="bold")
    ax.plot([0.5, 0.25], [0.75, 0.72], color="black", lw=1.2)
    ax.plot([0.5, 0.75], [0.75, 0.72], color="black", lw=1.2)

    pmmh = df.loc["PMMH"]
    hmc = df.loc["HMC_NUTS"]
    pmmh_text = (f"Acc: {pmmh['acceptance']:.2f}\n"
                 f"ESS/s: {pmmh['ess_per_sec_sigma_v']:.1f}, {pmmh['ess_per_sec_sigma_w']:.1f}\n"
                 f"Time: {pmmh['runtime_s']:.1f}s")
    hmc_text = (f"Acc: {hmc['acceptance']:.2f}\n"
                f"ESS/s: {hmc['ess_per_sec_sigma_v']:.1f}, {hmc['ess_per_sec_sigma_w']:.1f}\n"
                f"Time: {hmc['runtime_s']:.1f}s")
    ax.text(0.25, 0.48, pmmh_text, ha="center", va="center", fontsize=10)
    ax.text(0.75, 0.48, hmc_text, ha="center", va="center", fontsize=10)

    fig_path = out_dir / "pmmh_vs_hmc_tree.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved tree plot: {fig_path}")


def plot_metrics_bar(df: pd.DataFrame, out_dir: Path) -> None:
    """Bar plot for metrics comparing Li/PMMH/HMC in a single row."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = list(df.columns)
    metric_labels = {
        "acceptance": "Acceptance",
        "ess_sigma_v": "ESS_v",
        "ess_sigma_w": "ESS_w",
        "ess_per_sec_sigma_v": "ESS/s_v",
        "ess_per_sec_sigma_w": "ESS/s_w",
        "runtime_s": "Time",
        "mean_sigma_v": "Mean_v",
        "mean_sigma_w": "Mean_w",
        "std_sigma_v": "Std_v",
        "std_sigma_w": "Std_w",
        "rmse_state": "RMSE_x",
    }

    methods = ["Li_Invertible", "PMMH", "HMC_NUTS"]
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(2.1 * n_metrics, 3.4), sharey=False)
    if n_metrics == 1:
        axes = [axes]

    for i, metric in enumerate(metrics):
        ax = axes[i]
        vals = [df.loc[m, metric] for m in methods]
        ax.bar([0, 1, 2], vals, color=["#4C78A8", "#72B7B2", "#F58518"], width=0.5)
        ax.set_title(metric_labels.get(metric, metric), fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Li", "PMMH", "HMC"], fontsize=8, rotation=0)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for j, v in enumerate(vals):
            label = "NA" if np.isnan(v) else f"{v:.2f}"
            if not np.isnan(v):
                ax.text(j, v, label, ha="center", va="bottom", fontsize=8)
            else:
                ax.text(j, 0.0, label, ha="center", va="bottom", fontsize=8)

    fig_path = out_dir / "pmmh_vs_hmc_metrics.png"
    plt.tight_layout(pad=0.6, w_pad=0.8)
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved metrics bar plot: {fig_path}")


def main():
    """Main function."""
    enable_gpu_if_available()
    # Generate data
    T = 100
    true_sigma_v = 10.0
    true_sigma_w = 1.0
    
    print("Generating synthetic data...")
    x_true, y = generate_data(T, sigma_v=true_sigma_v, sigma_w=true_sigma_w, seed=0)
    y_tf = tf.constant(y, dtype=tf.float32)
    
    print(f"Data: T={T}, sigma_v={true_sigma_v}, sigma_w={true_sigma_w}")
    print()
    
    # Output directory
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[4]
    save_dir = project_root / "docs" / "part2" / "bonus1"
    
    # Compare methods (reduced iterations for faster testing)
    df = compare_methods(
        y_tf,
        x_true=x_true,
        true_sigma_v=true_sigma_v,
        true_sigma_w=true_sigma_w,
        n_pmmh_iters=20,  # Reduced for faster testing
        n_hmc_results=20,  # Reduced for faster testing
        n_hmc_burnin=5,  # Reduced for faster testing
        save_dir=save_dir,
    )
    
    print("=" * 70)
    print("Comparison Summary")
    print("=" * 70)
    print(df.to_string())
    print("=" * 70)

    # Plot metrics only
    plot_metrics_bar(df, save_dir)


if __name__ == "__main__":
    main()
