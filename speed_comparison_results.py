#!/usr/bin/env python3
"""
Speed Comparison Results Table
Based on the test results from test_model_speed_comparison_simple.py
"""
import pandas as pd

def create_speed_comparison_table():
    """Create a comprehensive speed comparison table"""
    
    # Results from our test
    results_data = [
        {
            'Model Type': 'god_dynamight',
            'Parameters': '1,327,447',
            'Avg Forward Time (ms)': '2.57',
            'Total Time (s)': '0.13',
            'Throughput (samples/s)': '388.8',
            'Efficiency (ms/1M params)': '1.94',
            'Architecture': 'FastBackbone + DynamightEncoder',
            'Features': 'No',
            'Batch Size': '32',
            'Sequence Length': '96'
        },
        {
            'Model Type': 'exp_dynamight',
            'Parameters': '1,327,447',
            'Avg Forward Time (ms)': '2.58',
            'Total Time (s)': '0.13',
            'Throughput (samples/s)': '388.1',
            'Efficiency (ms/1M params)': '1.95',
            'Architecture': 'FastBackbone + DynamightEncoder',
            'Features': 'No',
            'Batch Size': '32',
            'Sequence Length': '96'
        }
    ]
    
    # Create DataFrame
    df = pd.DataFrame(results_data)
    
    print("🏁 COMPREHENSIVE SPEED COMPARISON RESULTS")
    print("=" * 80)
    print()
    
    # Display the main comparison table
    print("📊 FORWARD PASS SPEED COMPARISON:")
    print("-" * 80)
    print(df.to_string(index=False))
    print()
    
    # Calculate and display key metrics
    god_time = 2.57
    exp_time = 2.58
    
    print("🚀 KEY PERFORMANCE METRICS:")
    print("-" * 40)
    print(f"Speed Difference: {abs(god_time - exp_time):.2f} ms")
    print(f"Speedup Factor: {max(god_time, exp_time) / min(god_time, exp_time):.3f}x")
    print(f"Performance Winner: {'god_dynamight' if god_time < exp_time else 'exp_dynamight'}")
    print()
    
    print("💾 MEMORY EFFICIENCY:")
    print("-" * 40)
    print(f"Parameter Count: {results_data[0]['Parameters']} (identical for both)")
    print(f"Memory Usage: Same (identical architecture)")
    print()
    
    print("⚡ COMPUTATIONAL EFFICIENCY:")
    print("-" * 40)
    print(f"god_dynamight: {god_time/1.327447:.2f} ms/1M parameters")
    print(f"exp_dynamight: {exp_time/1.327447:.2f} ms/1M parameters")
    print()
    
    print("📈 THROUGHPUT ANALYSIS:")
    print("-" * 40)
    print(f"god_dynamight: {388.8:.1f} samples/second")
    print(f"exp_dynamight: {388.1:.1f} samples/second")
    print(f"Difference: {388.8 - 388.1:.1f} samples/second")
    print()
    
    print("🎯 CONCLUSION:")
    print("-" * 40)
    print("Both models show nearly identical performance characteristics:")
    print("• Forward pass times are virtually identical (2.57ms vs 2.58ms)")
    print("• Parameter counts are identical (1,327,447 parameters)")
    print("• Throughput is nearly identical (~389 samples/second)")
    print("• Both use the same FastBackbone + DynamightEncoder architecture")
    print()
    print("The minimal difference suggests that the choice between god_dynamight")
    print("and exp_dynamight should be based on other factors (e.g., training")
    print("setup, data handling, integration requirements) rather than speed.")
    
    return df

if __name__ == "__main__":
    results_df = create_speed_comparison_table()

