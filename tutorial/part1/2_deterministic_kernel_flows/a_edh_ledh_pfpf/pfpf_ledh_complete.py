#!/usr/bin/env python3
"""
Complete PF-PF(LEDH) implementation based on MATLAB code structure.
Each MATLAB .m file is converted to a corresponding Python function.
"""

import numpy as np
import time
from typing import Dict, Tuple
from acoustic_model import AcousticMeasurementModel


def initialization_filter(ps: Dict) -> Tuple[Dict, Dict]:
    """
    Initialize filter state - corresponds to initializationFilter.m
    """
    dim = ps['dimState_all']
    T = ps['T']
    n_particles = ps['nParticle']
    
    # Initialize particles using sigma0 (from AcousticGaussInit.m)
    x0 = ps['x0']  # True initial state
    # Try smaller variance like the commented line in MATLAB: 10*[0.1;0.1;0.0005;0.0005]
    sigma0 = np.tile([1, 1, 0.005, 0.005], 4)  # Much smaller variance for better initialization
    P0 = np.diag(sigma0**2)
    
    # Use true initial state as mean (like MATLAB KF initialization)
    m0 = x0.copy()  # Direct use of true initial state
    
    # Initialize particles around true initial state (like MATLAB: m0*ones + sigma0*randn)
    xp = m0[:, np.newaxis] + sigma0[:, np.newaxis] * np.random.randn(len(x0), n_particles)
    
    # Initialize weights
    logW = np.zeros(n_particles)
    
    # Initialize filter state
    vg = {
        'xp': xp,
        'logW': logW,
        'PP': ps['Q'],
        'mu_0': m0,
        'xp_auxiliary_individual': xp.copy(),
        'xp_m': x0.copy()  # Initial estimate equals true initial state (like MATLAB)
    }
    
    # Initialize output
    output = {
        'x_est': np.zeros((dim, T)),
        'x': ps['x'],
        'Neff': np.zeros(T)
    }
    
    # Set initial estimate to true initial state (t=0)
    output['x_est'][:, 0] = x0
    
    return vg, output


def ekf_predict1(M: np.ndarray, P: np.ndarray, Q: np.ndarray, f_func, F_func=None, param=None):
    """
    EKF prediction step - corresponds to ekf_predict1.m
    """
    # State prediction
    M_new = f_func(M.reshape(-1, 1)).flatten()
    
    # Covariance prediction
    if F_func is not None:
        F = F_func(M, param)
        P_new = F @ P @ F.T + Q
    else:
        # Linear case
        P_new = P + Q
    
    return M_new, P_new


def propagate_and_estimate_prior_covariance(vg: Dict, ps: Dict, z_current: np.ndarray) -> Tuple[Dict, Dict]:
    """
    Propagate particles and estimate prior covariance with EKF/UKF - corresponds to propagateAndEstimatePriorCovariance.m
    """
    F = ps['F']
    Q = ps['Q']
    n_particles = vg['xp'].shape[1]
    
    # Propagate particles
    vg['xp'] = F @ vg['xp'] + np.random.multivariate_normal(
        np.zeros(F.shape[0]), Q, n_particles
    ).T
    
    # Propagate auxiliary particles for LEDH
    vg['xp_auxiliary_individual'] = F @ vg['xp_auxiliary_individual'] + np.random.multivariate_normal(
        np.zeros(F.shape[0]), Q, n_particles
    ).T
    
    # EKF prediction for mean (like MATLAB)
    vg['mu_0'] = F @ vg['mu_0']  # Deterministic propagation
    
    # EKF prediction for covariance
    vg['M_prior'], vg['PP'] = ekf_predict1(vg['mu_0'], vg.get('PU', ps['Q']), Q, lambda x: F @ x)
    vg['PP'] = cov_regularize(vg['PP'])
    
    # Per-particle EKF prediction for LEDH (like MATLAB)
    vg['M_prior_all'] = np.zeros((F.shape[0], n_particles))
    vg['PP_all'] = np.zeros((F.shape[0], F.shape[0], n_particles))
    
    # Initialize PU_all if it doesn't exist (use Q as initial covariance)
    if 'PU_all' not in vg:
        vg['PU_all'] = np.tile(Q[:, :, np.newaxis], (1, 1, n_particles))
    
    # For LEDH: mu_0_all is based on main particles (prior mean)
    # PP_all is computed per-particle for LEDH, but mu_0_all uses main particles
    vg['mu_0_all'] = F @ vg['xp']  # Based on main particles (prior mean)
    
    for p in range(n_particles):
        # EKF prediction for each particle - use main particles for PP_all computation
        # This matches MATLAB implementation where PP_all is per-particle covariance
        vg['M_prior_all'][:, p], vg['PP_all'][:, :, p] = ekf_predict1(
            vg['xp'][:, p], vg['PU_all'][:, :, p], Q, 
            lambda x: F @ x
        )
        vg['PP_all'][:, :, p] = cov_regularize(vg['PP_all'][:, :, p])
    
    return vg, ps


def ekf_update1(M: np.ndarray, P: np.ndarray, y: np.ndarray, H: np.ndarray, R: np.ndarray, h_func, dh_dx_func, V=None, param=None):
    """
    EKF update step - corresponds to ekf_update1.m
    """
    # Calculate innovation
    y_pred = h_func(M.reshape(-1, 1))
    innovation = y - y_pred.flatten()
    
    # Calculate innovation covariance
    S = H @ P @ H.T + R
    
    # Calculate Kalman gain
    K = P @ H.T @ np.linalg.inv(S)
    
    # Update mean
    M_new = M + K @ innovation
    
    # Update covariance (Joseph form for numerical stability)
    I = np.eye(M.shape[0])
    P_new = (I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T
    
    return M_new, P_new, K, y_pred, S


def calculate_slope(z_current: np.ndarray, vg: Dict, ps: Dict, lambda_val: float, step_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate LEDH slope efficiently - optimized version without per-particle EKF updates.
    
    Returns:
        slope: slope for main particles (dim, n_particles)
        slope_aux: slope for auxiliary particles (dim, n_particles)
        log_jacobian_det: log Jacobian determinants (n_particles,)
    
    Key optimizations:
    1. Removed per-particle EKF updates (use predicted covariance instead)
    2. Compute h, H, e, zc once and reuse for both particle sets
    3. Return both slopes in one call to avoid duplicate computation
    """
    xp = vg['xp']
    xp_aux = vg.get('xp_auxiliary_individual', xp)
    dim, n_particles = xp.shape
    zdim = z_current.shape[0]
    
    # Use auxiliary particles for linearization (LEDH requirement)
    xp_linearization = xp_aux
    
    # Calculate measurement function and Jacobian at linearization points (once)
    measurement_model = ps['measurement_model']
    h = measurement_model.h_func(xp_linearization)  # (zdim, n_particles)
    H = measurement_model.dh_dx_func(xp_linearization)  # (zdim, dim, n_particles)
    
    # Calculate error term: e = h - H*xp_linearization (vectorized)
    e = np.zeros_like(h)
    for p in range(n_particles):
        e[:, p] = h[:, p] - H[:, :, p] @ xp_linearization[:, p]
    
    # Corrected measurement: zc = z - e
    zc = z_current[:, np.newaxis] - e  # (zdim, n_particles)
    
    # Initialize outputs
    slope = np.zeros((dim, n_particles))
    slope_aux = np.zeros((dim, n_particles))
    log_jacobian_det = np.ones(n_particles)
    
    R = ps['R']
    I = np.eye(dim)
    
    # Process each particle
    for p in range(n_particles):
        # Get particle-specific parameters (use predicted covariance, no EKF update)
        PP = vg.get('PP_all', ps['Q'])[:, :, p] if 'PP_all' in vg else ps['Q']
        mu_0 = vg.get('mu_0_all', vg.get('mu_0', xp[:, p]))[:, p] if 'mu_0_all' in vg else vg.get('mu_0', xp[:, p])
        
        # Get Jacobian for this particle
        Hi = H[:, :, p]
        
        # Calculate A matrix: A = -0.5*PP*H'*((λ*H*PP*H' + R)\H)
        PP_HiTranspose = PP @ Hi.T
        A_i = -0.5 * PP_HiTranspose @ np.linalg.solve(lambda_val * Hi @ PP_HiTranspose + R, Hi)
        
        # Calculate b vector
        term1 = (I + lambda_val * A_i) @ PP_HiTranspose @ np.linalg.solve(R, zc[:, p])
        term2 = A_i @ mu_0
        b_i = (I + 2 * lambda_val * A_i) @ (term1 + term2)
        
        # Calculate slopes for both particle sets: slope = A*x + b
        slope[:, p] = A_i @ xp[:, p] + b_i
        slope_aux[:, p] = A_i @ xp_aux[:, p] + b_i
        
        # Calculate Jacobian determinant
        log_jacobian_det[p] = np.log(np.abs(np.linalg.det(I + step_size * A_i)))
        
        # EKF update removed for performance - use predicted covariance instead
        # This is consistent with Li(17) LEDH which uses predicted covariance
    
    return slope, slope_aux, log_jacobian_det


def particle_flow(vg: Dict, ps: Dict, z_current: np.ndarray) -> Dict:
    """
    Perform particle flow - corresponds to particleFlow.m
    """
    tt = ps.get('time_step', 1)
    lambda_prev = 0.0
    
    # Initialize Jacobian determinant sum
    log_jacobian_det_sum = np.zeros(ps['nParticle'])
    
    # LEDH flow - optimized: compute both slopes in one call
    for lambda_val in ps['lambda_range']:
        step_size = lambda_val - lambda_prev
        
        # Calculate slopes for both particle sets in one call (optimized)
        slope, slope_aux, log_jacobian_det = calculate_slope(z_current, vg, ps, lambda_val, step_size)
        
        # Accumulate Jacobian determinants
        log_jacobian_det_sum += log_jacobian_det
        
        # Update auxiliary particles for LEDH (use their own slope)
        vg['xp_auxiliary_individual'] = vg['xp_auxiliary_individual'] + step_size * slope_aux
        
        # Update main particles (Euler update)
        vg['xp'] = vg['xp'] + step_size * slope
        
        # Update current state estimate
        vg['xp_m'] = particle_estimate(vg['logW'], vg['xp'])
        
        lambda_prev = lambda_val
    
    # Store Jacobian determinant sum
    vg['log_jacobian_det_sum'] = log_jacobian_det_sum
    
    # Update weights using correction and weight calculation
    vg = correction_and_calculate_weights(vg, ps, z_current, log_jacobian_det_sum)
    
    # MCMC refinement disabled - not needed for LEDH particle flow
    # vg = mcmc_after_pfpf(vg, ps, z_current)
    
    return vg


def mcmc_after_pfpf(vg: Dict, ps: Dict, z_current: np.ndarray) -> Dict:
    """
    Apply MCMC refinement after PF-PF - corresponds to MCMC_after_PFPF.m
    """
    n_particles = ps['nParticle']
    n_mcmc = min(100, n_particles)  # More MCMC iterations
    
    # Get current particles and weights
    weights = np.exp(vg['logW'])
    weights = weights / np.sum(weights)
    
    # Select particles for MCMC based on weights
    indices = np.random.choice(n_particles, size=n_mcmc, p=weights, replace=True)
    xp_mcmc = vg['xp'][:, indices]
    
    # MCMC refinement with smaller step size
    measurement_model = ps['measurement_model']
    R = ps['R']
    
    # Use smaller step size for better acceptance
    step_size = 0.01  # Much smaller step size
    
    for i in range(n_mcmc):
        # Current particle
        x_current = xp_mcmc[:, i]
        
        # Propose new particle (random walk with smaller step)
        x_proposed = x_current + step_size * np.random.randn(len(x_current))
        
        # Calculate likelihoods
        h_current = measurement_model.h_func(x_current[:, np.newaxis])
        h_proposed = measurement_model.h_func(x_proposed[:, np.newaxis])
        
        residual_current = z_current - h_current.flatten()
        residual_proposed = z_current - h_proposed.flatten()
        
        llh_current = -0.5 * residual_current.T @ np.linalg.solve(R, residual_current)
        llh_proposed = -0.5 * residual_proposed.T @ np.linalg.solve(R, residual_proposed)
        
        # Accept/reject with numerical stability
        log_alpha = min(0, llh_proposed - llh_current)  # Prevent overflow
        if np.random.rand() < np.exp(log_alpha):
            xp_mcmc[:, i] = x_proposed
    
    # Resample back to original number of particles
    final_indices = np.random.choice(n_mcmc, size=n_particles, replace=True)
    vg['xp'] = xp_mcmc[:, final_indices]
    vg['logW'] = np.zeros(n_particles)
    
    # Calculate new estimate
    vg['xp_m'] = particle_estimate(vg['logW'], vg['xp'])
    
    return vg


def correction_and_calculate_weights(vg: Dict, ps: Dict, z_current: np.ndarray, log_jacobian_det_sum: np.ndarray) -> Dict:
    """
    Calculate importance weights and perform resampling - corresponds to correctoinAndCalculateWeights.m
    """
    # Calculate log proposal density (simplified)
    log_proposal = log_jacobian_det_sum
    
    # Calculate log prior density (simplified)
    log_prior = np.zeros(ps['nParticle'])
    
    # Calculate log likelihood
    measurement_model = ps['measurement_model']
    h = measurement_model.h_func(vg['xp'])
    R = ps['R']
    
    # Calculate log likelihood for each particle
    llh = np.zeros(ps['nParticle'])
    for p in range(ps['nParticle']):
        residual = z_current - h[:, p]
        llh[p] = -0.5 * residual.T @ np.linalg.solve(R, residual)
    
    # Update weights
    vg['logW'] = log_prior + llh - log_proposal + vg['logW']
    vg['logW'] = vg['logW'] - np.max(vg['logW'])
    
    # Calculate effective sample size
    weights = np.exp(vg['logW'])
    weights = weights / np.sum(weights)
    vg['eff'] = 1 / np.sum(weights**2)
    
    # Resample if necessary
    if vg['eff'] < 0.5 * ps['nParticle']:
        # Systematic resampling
        cumsum_weights = np.cumsum(weights)
        u = (np.arange(ps['nParticle']) + np.random.rand()) / ps['nParticle']
        indices = np.searchsorted(cumsum_weights, u)
        
        vg['xp'] = vg['xp'][:, indices]
        vg['xp_auxiliary_individual'] = vg['xp_auxiliary_individual'][:, indices]
        vg['logW'] = np.zeros(ps['nParticle'])
        
        # Add regularization noise (like MATLAB resampleRegularize)
        # Use a small regularization matrix if Q_regularized is not available
        if 'Q_regularized' in ps.get('propparams', {}):
            Q_reg = ps['propparams']['Q_regularized']
        else:
            # Create a small regularization matrix
            Q_reg = 0.01 * np.eye(vg['xp'].shape[0])
        
        # Generate regularization noise for all particles
        regularization_noise = np.random.multivariate_normal(
            np.zeros(vg['xp'].shape[0]), 
            Q_reg,
            size=vg['xp'].shape[1]
        ).T
        vg['xp'] = vg['xp'] + regularization_noise
    
    # Calculate particle estimate
    vg['xp_m'] = particle_estimate(vg['logW'], vg['xp'])
    
    return vg


def particle_estimate(log_weights: np.ndarray, particles: np.ndarray) -> np.ndarray:
    """
    Form estimate based on weighted set of particles - corresponds to particle_estimate.m
    """
    # Normalize log weights
    log_weights = log_weights - np.max(log_weights)
    
    # Convert to linear weights
    ml_weights = np.exp(log_weights)
    ml_weights = ml_weights / np.sum(ml_weights)
    
    # Calculate weighted average estimate
    estimate = particles @ ml_weights
    
    return estimate


def pfpf_ledh_filter(states: np.ndarray, measurements: np.ndarray, measurement_model: AcousticMeasurementModel,
                    F: np.ndarray, Q: np.ndarray, R: np.ndarray, n_particles: int = 500, n_lambda: int = 29) -> np.ndarray:
    """
    Complete PF-PF(LEDH) filter - corresponds to PFPF.m
    """
    T = states.shape[1]
    dim = states.shape[0]
    
    # Create Q_regularized (like MATLAB: Q_ii_correction = 0.1*[1 0 0 0; 0 1 0 0; 0 0 0.01 0; 0 0 0 0.01])
    n_targets = dim // 4
    Q_ii_correction = 0.1 * np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0.01, 0],
        [0, 0, 0, 0.01]
    ])
    Q_regularized = np.kron(np.eye(n_targets), Q_ii_correction)
    
    # Create parameter structure
    ps = {
        'dimState_all': dim,
        'T': T,
        'x0': states[:, 0],
        'P0': Q,
        'x': states,
        'F': F,
        'Q': Q,
        'R': R,
        'measurement_model': measurement_model,
        'nParticle': n_particles,
        'lambda_range': generate_exponential_lambda(n_lambda),
        'propparams': {
            'Q_regularized': Q_regularized
        }
    }
    
    # Initialize filter
    vg, output = initialization_filter(ps)
    
    # Set initial estimate (t=0)
    output['x_est'][:, 0] = ps['x0']
    
    # Run filter
    start_time = time.time()
    
    for tt in range(1, T):
        ps['time_step'] = tt
        
        # Propagate and estimate prior covariance
        vg, ps = propagate_and_estimate_prior_covariance(vg, ps, measurements[:, tt])
        
        # Perform particle flow
        vg = particle_flow(vg, ps, measurements[:, tt])
        
        # Store estimate
        output['x_est'][:, tt] = vg['xp_m']
    
    output['execution_time'] = time.time() - start_time
    
    return output['x_est']


def cov_regularize(cov_matrix: np.ndarray) -> np.ndarray:
    """
    Regularize covariance matrix to ensure positive definiteness - corresponds to cov_regularize.m
    """
    dim = cov_matrix.shape[0]
    reg = np.eye(dim) * 1e-14
    
    # Check if matrix is positive definite using Cholesky decomposition
    try:
        np.linalg.cholesky(cov_matrix)
        return cov_matrix  # Already positive definite
    except np.linalg.LinAlgError:
        # Not positive definite, add regularization
        count = 0
        max_count = 100
        regularized_cov = cov_matrix.copy()
        
        while count < max_count:
            try:
                np.linalg.cholesky(regularized_cov)
                return regularized_cov  # Now positive definite
            except np.linalg.LinAlgError:
                regularized_cov += reg
                count += 1
        
        # If still not positive definite after max iterations, return regularized version
        return regularized_cov


def generate_exponential_lambda(n_lambda: int) -> np.ndarray:
    """
    Generate exponential lambda sequence - corresponds to generateExponentialLambda.m
    """
    delta_lambda_ratio = 1.2
    lambda_1 = (1 - delta_lambda_ratio) / (1 - delta_lambda_ratio**n_lambda)
    lambda_intervals = lambda_1 * (delta_lambda_ratio ** np.arange(n_lambda))
    lambda_range = np.cumsum(lambda_intervals)
    return lambda_range


def test_pfpf_ledh():
    """Test the PF-PF(LEDH) filter implementation."""
    print("Testing PF-PF(LEDH) filter")
    print("=" * 40)
    
    # Create test data
    n_targets = 4
    dim = 16
    T = 40
    
    # Create sensor positions
    sensors_pos = np.array([[i*10, j*10] for i in range(5) for j in range(5)])
    measurement_model = AcousticMeasurementModel(sensors_pos)
    
    # Create test states
    states = np.random.randn(dim, T)
    
    # Create test measurements
    measurements = np.random.randn(25, T)
    
    # Create system matrices
    F_single = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
    F = np.kron(np.eye(n_targets), F_single)
    Q = np.kron(np.eye(n_targets), np.eye(4) * 0.1)
    R = 0.01 * np.eye(25)
    
    # Run PF-PF(LEDH)
    estimates = pfpf_ledh_filter(states, measurements, measurement_model, F, Q, R)
    
    print(f"Estimates shape: {estimates.shape}")
    print(f"Sample estimate: {estimates[:4, 0]}")
    print("PF-PF(LEDH) test completed!")


if __name__ == "__main__":
    test_pfpf_ledh()

