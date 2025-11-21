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
    ss_res = np.sum((y_true_clean - y_pred_clean)**2)
    ss_tot = np.sum((y_true_clean - np.mean(y_true_clean))**2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    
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
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # (a) Runtime comparison
    if performance_data:
        df = pd.DataFrame(performance_data)
        sv_data = df[df['Model'] == 'SV']
        rb_data = df[df['Model'] == 'RB']
        
        x_pos = np.arange(len(sv_data))
        axes[0, 0].bar(x_pos, sv_data['Runtime(s)'], alpha=0.7, color=['red', 'blue', 'green'])
        axes[0, 0].set_title('(a) SV Model: Runtime Comparison', fontweight='bold', fontsize=14)
        axes[0, 0].set_xlabel('Filter Type', fontsize=12)
        axes[0, 0].set_ylabel('Runtime (seconds)', fontsize=12)
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels(sv_data['Filter'])
        axes[0, 0].tick_params(labelsize=11)
        
        x_pos = np.arange(len(rb_data))
        axes[0, 1].bar(x_pos, rb_data['Runtime(s)'], alpha=0.7, color=['red', 'blue', 'green'])
        axes[0, 1].set_title('(b) RB Model: Runtime Comparison', fontweight='bold', fontsize=14)
        axes[0, 1].set_xlabel('Filter Type', fontsize=12)
        axes[0, 1].set_ylabel('Runtime (seconds)', fontsize=12)
        axes[0, 1].set_xticks(x_pos)
        axes[0, 1].set_xticklabels(rb_data['Filter'])
        axes[0, 1].tick_params(labelsize=11)
        
        # (c) Memory usage comparison
        x_pos = np.arange(len(sv_data))
        axes[0, 2].bar(x_pos, sv_data['Memory(MB)'], alpha=0.7, color=['red', 'blue', 'green'])
        axes[0, 2].set_title('(c) SV Model: Memory Usage', fontweight='bold', fontsize=14)
        axes[0, 2].set_xlabel('Filter Type', fontsize=12)
        axes[0, 2].set_ylabel('Memory (MB)', fontsize=12)
        axes[0, 2].set_xticks(x_pos)
        axes[0, 2].set_xticklabels(sv_data['Filter'])
        axes[0, 2].tick_params(labelsize=11)
        
        # (d) Accuracy comparison (RMSE)
        x_pos = np.arange(len(sv_data))
        axes[1, 0].bar(x_pos, sv_data['RMSE'], alpha=0.7, color=['red', 'blue', 'green'])
        axes[1, 0].set_title('(d) SV Model: RMSE Comparison', fontweight='bold', fontsize=14)
        axes[1, 0].set_xlabel('Filter Type', fontsize=12)
        axes[1, 0].set_ylabel('RMSE', fontsize=12)
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(sv_data['Filter'])
        axes[1, 0].tick_params(labelsize=11)
        
        # (e) R² comparison
        x_pos = np.arange(len(sv_data))
        axes[1, 1].bar(x_pos, sv_data['R²'], alpha=0.7, color=['red', 'blue', 'green'])
        axes[1, 1].set_title('(e) SV Model: R² Comparison', fontweight='bold', fontsize=14)
        axes[1, 1].set_xlabel('Filter Type', fontsize=12)
        axes[1, 1].set_ylabel('R² Score', fontsize=12)
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(sv_data['Filter'])
        axes[1, 1].tick_params(labelsize=11)
        
        # (f) Performance summary table
        axes[1, 2].axis('off')
        table_data = []
        for _, row in df.iterrows():
            table_data.append([
                f"{row['Model']}_{row['Filter']}",
                f"{row['RMSE']:.4f}",
                f"{row['MAE']:.4f}",
                f"{row['R²']:.4f}",
                f"{row['Runtime(s)']:.3f}",
                f"{row['Memory(MB)']:.1f}"
            ])
        
        table = axes[1, 2].table(cellText=table_data,
                                colLabels=['Filter', 'RMSE', 'MAE', 'R²', 'Runtime(s)', 'Memory(MB)'],
                                cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        axes[1, 2].set_title('(f) Performance Summary', fontweight='bold', fontsize=14)
    
    plt.tight_layout()
    
    # Save results
    output_dir = "/vast/projects/dyer1/lab/user/zihao/SSM_PF/docs/part1/1_warmup/2d_performance"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "comprehensive_2d_analysis.png")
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