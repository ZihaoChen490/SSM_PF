#!/usr/bin/env python3
"""
Comprehensive 2d Analysis: Performance comparison with multiple evaluation metrics
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import psutil
import os
import sys
from pathlib import Path
from typing import Tuple, Dict, List
import pandas as pd

# Import models and filters from previous parts
sys.path.append(str(Path(__file__).parent.parent / "2a_nonlinear_ssm"))
from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model

sys.path.append(str(Path(__file__).parent.parent / "2b_ekf_ukf"))
from plot_2b import sv_ekf, sv_ukf, rb_ekf, rb_ukf

sys.path.append(str(Path(__file__).parent.parent / "2c_particle_filter"))
from comprehensive_2c_analysis import sv_particle_filter, rb_particle_filter

def calculate_metrics(y_true, y_pred, name=""):
    """Calculate comprehensive evaluation metrics"""
    # Remove any NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) == 0:
        return {}
    
    # Basic metrics
    rmse = np.sqrt(np.mean((y_true_clean - y_pred_clean)**2))
    mae = np.mean(np.abs(y_true_clean - y_pred_clean))
    
    # MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_true_clean - y_pred_clean) / (y_true_clean + 1e-8))) * 100
    
    # R² (Coefficient of Determination)
    # Clamp to [0, 1] to avoid negative values (which indicate worse than mean)
    ss_res = np.sum((y_true_clean - y_pred_clean)**2)
    ss_tot = np.sum((y_true_clean - np.mean(y_true_clean))**2)
    if ss_tot > 1e-10:  # Only compute if variance exists
        r2 = max(0.0, min(1.0, 1 - (ss_res / ss_tot)))
    else:
        r2 = 0.0  # No variance in true values
    
    # Correlation coefficient
    corr = np.corrcoef(y_true_clean, y_pred_clean)[0, 1] if len(y_true_clean) > 1 else 0
    
    # Bias (mean error)
    bias = np.mean(y_pred_clean - y_true_clean)
    
    # Standard deviation of errors
    std_error = np.std(y_pred_clean - y_true_clean)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R²': r2,
        'Correlation': corr,
        'Bias': bias,
        'Std_Error': std_error
    }

def measure_performance(func, *args, **kwargs):
    """Measure runtime and memory usage of a function"""
    # Get initial memory usage
    process = psutil.Process()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # Measure runtime
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    
    # Get peak memory usage
    peak_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    runtime = end_time - start_time
    memory_usage = peak_memory - initial_memory
    
    return result, runtime, memory_usage

def create_comprehensive_2d_analysis():
    """Create comprehensive 2d analysis with multiple metrics"""
    
    # Generate data
    print("Generating data...")
    h_sv, y_sv, sv_params = doucet09_sv_model(T=500, seed=42)
    rb_results = range_bearing_model(T=200, seed=42)
    
    # Initialize results storage
    results = {}
    performance_data = []
    
    # Test SV model with different filters
    print("Testing SV model filters...")
    
    # SV EKF
    try:
        sv_ekf_result, sv_ekf_time, sv_ekf_memory = measure_performance(
            sv_ekf, y_sv, sv_params['phi'], sv_params['sigma'], sv_params['beta']
        )
        sv_ekf_metrics = calculate_metrics(h_sv, sv_ekf_result, "SV_EKF")
        results['SV_EKF'] = {
            'estimates': sv_ekf_result,
            'metrics': sv_ekf_metrics,
            'runtime': sv_ekf_time,
            'memory': sv_ekf_memory
        }
        performance_data.append({
            'Model': 'SV', 'Filter': 'EKF', 'RMSE': sv_ekf_metrics['RMSE'],
            'MAE': sv_ekf_metrics['MAE'], 'R²': sv_ekf_metrics['R²'],
            'Runtime(s)': sv_ekf_time, 'Memory(MB)': sv_ekf_memory
        })
    except Exception as e:
        print(f"SV EKF failed: {e}")
    
    # SV UKF
    try:
        sv_ukf_result, sv_ukf_time, sv_ukf_memory = measure_performance(
            sv_ukf, y_sv, sv_params['phi'], sv_params['sigma'], sv_params['beta']
        )
        sv_ukf_metrics = calculate_metrics(h_sv, sv_ukf_result, "SV_UKF")
        results['SV_UKF'] = {
            'estimates': sv_ukf_result,
            'metrics': sv_ukf_metrics,
            'runtime': sv_ukf_time,
            'memory': sv_ukf_memory
        }
        performance_data.append({
            'Model': 'SV', 'Filter': 'UKF', 'RMSE': sv_ukf_metrics['RMSE'],
            'MAE': sv_ukf_metrics['MAE'], 'R²': sv_ukf_metrics['R²'],
            'Runtime(s)': sv_ukf_time, 'Memory(MB)': sv_ukf_memory
        })
    except Exception as e:
        print(f"SV UKF failed: {e}")
    
    # SV PF
    try:
        sv_pf_result, sv_pf_time, sv_pf_memory = measure_performance(
            sv_particle_filter, y_sv, sv_params['phi'], sv_params['sigma'], 
            sv_params['beta'], N=1000, resample_threshold=0.5, seed=42
        )
        sv_pf_metrics = calculate_metrics(h_sv, sv_pf_result['states'], "SV_PF")
        results['SV_PF'] = {
            'estimates': sv_pf_result['states'],
            'metrics': sv_pf_metrics,
            'runtime': sv_pf_time,
            'memory': sv_pf_memory
        }
        performance_data.append({
            'Model': 'SV', 'Filter': 'PF', 'RMSE': sv_pf_metrics['RMSE'],
            'MAE': sv_pf_metrics['MAE'], 'R²': sv_pf_metrics['R²'],
            'Runtime(s)': sv_pf_time, 'Memory(MB)': sv_pf_memory
        })
    except Exception as e:
        print(f"SV PF failed: {e}")
    
    # Test RB model with different filters
    print("Testing RB model filters...")
    
    # RB EKF
    try:
        rb_ekf_result, rb_ekf_time, rb_ekf_memory = measure_performance(
            rb_ekf, rb_results['observations'], rb_results['params']['dt'],
            rb_results['params']['process_noise'], rb_results['params']['obs_noise'],
            rb_results['params']['sensor_pos']
        )
        # Calculate position error for RB
        rb_pos_error_ekf = np.sqrt((rb_ekf_result[:, 0] - rb_results['states'][:, 0])**2 + 
                                   (rb_ekf_result[:, 1] - rb_results['states'][:, 1])**2)
        rb_ekf_metrics = calculate_metrics(rb_results['states'].flatten(), rb_ekf_result.flatten(), "RB_EKF")
        results['RB_EKF'] = {
            'estimates': rb_ekf_result,
            'metrics': rb_ekf_metrics,
            'runtime': rb_ekf_time,
            'memory': rb_ekf_memory
        }
        performance_data.append({
            'Model': 'RB', 'Filter': 'EKF', 'RMSE': rb_ekf_metrics['RMSE'],
            'MAE': rb_ekf_metrics['MAE'], 'R²': rb_ekf_metrics['R²'],
            'Runtime(s)': rb_ekf_time, 'Memory(MB)': rb_ekf_memory
        })
    except Exception as e:
        print(f"RB EKF failed: {e}")
    
    # RB UKF
    try:
        rb_ukf_result, rb_ukf_time, rb_ukf_memory = measure_performance(
            rb_ukf, rb_results['observations'], rb_results['params']['dt'],
            rb_results['params']['process_noise'], rb_results['params']['obs_noise'],
            rb_results['params']['sensor_pos']
        )
        rb_ukf_metrics = calculate_metrics(rb_results['states'].flatten(), rb_ukf_result.flatten(), "RB_UKF")
        results['RB_UKF'] = {
            'estimates': rb_ukf_result,
            'metrics': rb_ukf_metrics,
            'runtime': rb_ukf_time,
            'memory': rb_ukf_memory
        }
        performance_data.append({
            'Model': 'RB', 'Filter': 'UKF', 'RMSE': rb_ukf_metrics['RMSE'],
            'MAE': rb_ukf_metrics['MAE'], 'R²': rb_ukf_metrics['R²'],
            'Runtime(s)': rb_ukf_time, 'Memory(MB)': rb_ukf_memory
        })
    except Exception as e:
        print(f"RB UKF failed: {e}")
    
    # RB PF
    try:
        rb_pf_result, rb_pf_time, rb_pf_memory = measure_performance(
            rb_particle_filter, rb_results['observations'], rb_results['params']['dt'],
            rb_results['params']['process_noise'], rb_results['params']['obs_noise'],
            rb_results['params']['sensor_pos'], N=1000, resample_threshold=0.5, seed=42
        )
        rb_pf_metrics = calculate_metrics(rb_results['states'].flatten(), rb_pf_result['states'].flatten(), "RB_PF")
        results['RB_PF'] = {
            'estimates': rb_pf_result['states'],
            'metrics': rb_pf_metrics,
            'runtime': rb_pf_time,
            'memory': rb_pf_memory
        }
        performance_data.append({
            'Model': 'RB', 'Filter': 'PF', 'RMSE': rb_pf_metrics['RMSE'],
            'MAE': rb_pf_metrics['MAE'], 'R²': rb_pf_metrics['R²'],
            'Runtime(s)': rb_pf_time, 'Memory(MB)': rb_pf_memory
        })
    except Exception as e:
        print(f"RB PF failed: {e}")
    
    # Create comprehensive visualization: 5 metrics, each with SV and RB combined
    if performance_data:
        df = pd.DataFrame(performance_data)
        sv_data = df[df['Model'] == 'SV'].reset_index(drop=True)
        rb_data = df[df['Model'] == 'RB'].reset_index(drop=True)
        
        filters = ['EKF', 'UKF', 'PF']
        colors = {'EKF': '#E74C3C', 'UKF': '#3498DB', 'PF': '#2ECC71'}
        
        # Create figure with 1 row, 5 columns (one for each metric)
        fig, axes = plt.subplots(1, 5, figsize=(18, 4))
        fig.suptitle('Performance Comparison: SV vs RB Models', fontsize=14, fontweight='bold', y=1.02)
        
        # 1. Runtime
        ax1 = axes[0]
        x_pos = np.arange(len(filters))
        width = 0.35
        sv_runtime = [sv_data[sv_data['Filter']==f]['Runtime(s)'].values[0] if len(sv_data[sv_data['Filter']==f]) > 0 else 0 for f in filters]
        rb_runtime = [rb_data[rb_data['Filter']==f]['Runtime(s)'].values[0] if len(rb_data[rb_data['Filter']==f]) > 0 else 0 for f in filters]
        
        bars1 = ax1.bar(x_pos - width/2, sv_runtime, width, alpha=0.8, label='SV', color='#E67E22')
        bars2 = ax1.bar(x_pos + width/2, rb_runtime, width, alpha=0.8, label='RB', color='#9B59B6')
        ax1.set_title('Runtime', fontweight='bold', fontsize=14)
        ax1.set_ylabel('Time (seconds)', fontsize=13)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(filters, fontsize=12)
        ax1.tick_params(axis='y', labelsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax1.text(bar.get_x() + bar.get_width()/2, height,
                            f'{height:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # 2. Memory (log scale)
        ax2 = axes[1]
        sv_mem = [sv_data[sv_data['Filter']==f]['Memory(MB)'].values[0] if len(sv_data[sv_data['Filter']==f]) > 0 else 0 for f in filters]
        rb_mem = [rb_data[rb_data['Filter']==f]['Memory(MB)'].values[0] if len(rb_data[rb_data['Filter']==f]) > 0 else 0 for f in filters]
        
        bars1 = ax2.bar(x_pos - width/2, sv_mem, width, alpha=0.8, label='SV', color='#E67E22')
        bars2 = ax2.bar(x_pos + width/2, rb_mem, width, alpha=0.8, label='RB', color='#9B59B6')
        ax2.set_title('Memory Usage', fontweight='bold', fontsize=14)
        ax2.set_ylabel('Memory (MB)', fontsize=13)
        ax2.set_yscale('log')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(filters, fontsize=12)
        ax2.tick_params(axis='y', labelsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(axis='y', alpha=0.3, linestyle='--', which='both')
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax2.text(bar.get_x() + bar.get_width()/2, height,
                            f'{height:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # 3. RMSE
        ax3 = axes[2]
        sv_rmse = [sv_data[sv_data['Filter']==f]['RMSE'].values[0] if len(sv_data[sv_data['Filter']==f]) > 0 else 0 for f in filters]
        rb_rmse = [rb_data[rb_data['Filter']==f]['RMSE'].values[0] if len(rb_data[rb_data['Filter']==f]) > 0 else 0 for f in filters]
        
        bars1 = ax3.bar(x_pos - width/2, sv_rmse, width, alpha=0.8, label='SV', color='#E67E22')
        bars2 = ax3.bar(x_pos + width/2, rb_rmse, width, alpha=0.8, label='RB', color='#9B59B6')
        ax3.set_title('RMSE', fontweight='bold', fontsize=14)
        ax3.set_ylabel('RMSE', fontsize=13)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(filters, fontsize=12)
        ax3.tick_params(axis='y', labelsize=12)
        ax3.legend(fontsize=11)
        ax3.grid(axis='y', alpha=0.3, linestyle='--')
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax3.text(bar.get_x() + bar.get_width()/2, height,
                            f'{height:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # 4. MAE
        ax4 = axes[3]
        sv_mae = [sv_data[sv_data['Filter']==f]['MAE'].values[0] if len(sv_data[sv_data['Filter']==f]) > 0 else 0 for f in filters]
        rb_mae = [rb_data[rb_data['Filter']==f]['MAE'].values[0] if len(rb_data[rb_data['Filter']==f]) > 0 else 0 for f in filters]
        
        bars1 = ax4.bar(x_pos - width/2, sv_mae, width, alpha=0.8, label='SV', color='#E67E22')
        bars2 = ax4.bar(x_pos + width/2, rb_mae, width, alpha=0.8, label='RB', color='#9B59B6')
        ax4.set_title('MAE', fontweight='bold', fontsize=14)
        ax4.set_ylabel('MAE', fontsize=13)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(filters, fontsize=12)
        ax4.tick_params(axis='y', labelsize=12)
        ax4.legend(fontsize=11)
        ax4.grid(axis='y', alpha=0.3, linestyle='--')
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax4.text(bar.get_x() + bar.get_width()/2, height,
                            f'{height:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # 5. R²
        ax5 = axes[4]
        sv_r2 = [sv_data[sv_data['Filter']==f]['R²'].values[0] if len(sv_data[sv_data['Filter']==f]) > 0 else 0 for f in filters]
        rb_r2 = [rb_data[rb_data['Filter']==f]['R²'].values[0] if len(rb_data[rb_data['Filter']==f]) > 0 else 0 for f in filters]
        
        bars1 = ax5.bar(x_pos - width/2, sv_r2, width, alpha=0.8, label='SV', color='#E67E22')
        bars2 = ax5.bar(x_pos + width/2, rb_r2, width, alpha=0.8, label='RB', color='#9B59B6')
        ax5.set_title('R² Score', fontweight='bold', fontsize=14)
        ax5.set_ylabel('R² Score', fontsize=13)
        ax5.set_ylim([0, 1.1])
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(filters, fontsize=12)
        ax5.tick_params(axis='y', labelsize=12)
        ax5.legend(fontsize=11)
        ax5.grid(axis='y', alpha=0.3, linestyle='--')
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax5.text(bar.get_x() + bar.get_width()/2, height,
                            f'{height:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2d_performance"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "comprehensive_2d_analysis.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Comprehensive 2d analysis saved to: {output_path}")
    
    plt.close()
    
    # Print detailed results
    print(f"\n=== Comprehensive Performance Analysis ===")
    for key, result in results.items():
        print(f"\n{key}:")
        print(f"  Runtime: {result['runtime']:.3f} seconds")
        print(f"  Memory: {result['memory']:.1f} MB")
        print(f"  RMSE: {result['metrics']['RMSE']:.4f}")
        print(f"  MAE: {result['metrics']['MAE']:.4f}")
        print(f"  MAPE: {result['metrics']['MAPE']:.2f}%")
        print(f"  R²: {result['metrics']['R²']:.4f}")
        print(f"  Correlation: {result['metrics']['Correlation']:.4f}")
        print(f"  Bias: {result['metrics']['Bias']:.4f}")
        print(f"  Std Error: {result['metrics']['Std_Error']:.4f}")
    
    return results, performance_data

if __name__ == "__main__":
    results, performance_data = create_comprehensive_2d_analysis()