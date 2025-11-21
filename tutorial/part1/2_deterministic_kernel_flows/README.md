# Part 1.2: Deterministic and Kernel Flows

This section implements three main deterministic particle flow methods as required:

## 📁 Directory Structure

### **a_edh_ledh_pfpf/** - EDH/LEDH/PF-PF Implementation
**Task a)**: Study EDH, LEDH flows and implement PF-PF framework
- **EDH Flow**: Daum(10), Daum(11) - Exact particle flow
- **LEDH Flow**: Local exact particle flow for improved stability  
- **PF-PF Framework**: Li(17) - Invertible particle flow particle filter
- **Implementation**: TensorFlow-based algorithms
- **Replication**: Main results from Li(17)

### **b_kernel_pff/** - Kernel Particle Flow Filter  
**Task b)**: Implement kernel-embedded particle flow filter in RKHS following Hu(21)
- **Scalar Kernel**: Standard scalar-valued kernel functions
- **Matrix-Valued Kernel**: Diagonal matrix-valued kernels for high-dimensional observations
- **High-Dimensional Analysis**: Prevent collapse of observed-variable marginals
- **Experiments**: Replicate figures 2-3 from Hu(21)
- **Comparison**: Scalar vs matrix-valued kernel performance

### **c_comparative_analysis/** - Comparative Analysis
**Task c)**: Compare EDH, LEDH, and kernel PFF methods
- **Method Comparison**: EDH vs LEDH vs Kernel PFF
- **Analysis Dimensions**: Nonlinearity, observation sparsity, dimension, conditioning
- **Stability Diagnostics**: Flow magnitude, Jacobian conditioning
- **Performance Analysis**: When each method excels or fails

## 🔬 Comparative Analysis (Task c)

### **Method Comparison**
- **EDH vs LEDH vs Kernel PFF**: Performance across different scenarios
- **Analysis Dimensions**:
  - **Nonlinearity**: How each method handles nonlinear dynamics
  - **Observation Sparsity**: Performance with sparse observations
  - **Dimensionality**: Scalability with state/observation dimensions
  - **Conditioning**: Numerical stability and conditioning

### **Stability Diagnostics**
- **Flow Magnitude**: Analysis of flow vector magnitudes
- **Jacobian Conditioning**: Condition number analysis of flow Jacobians
- **Numerical Stability**: Long-term stability assessment

## 🎯 Implementation Requirements

### **Task a) EDH/LEDH/PF-PF**
- [ ] Implement EDH flow following Daum(10), Daum(11)
- [ ] Implement LEDH flow for improved local stability
- [ ] Implement PF-PF framework following Li(17)
- [ ] Replicate main results from Li(17)
- [ ] Compare EDH, LEDH, PF-PF performance

### **Task b) Kernel PFF**
- [ ] Implement scalar kernel PFF
- [ ] Implement diagonal matrix-valued kernel PFF
- [ ] High-dimensional experiments (prevent marginal collapse)
- [ ] Replicate Hu(21) figures 2-3
- [ ] Compare scalar vs matrix-valued kernels

### **Task c) Comparative Analysis**
- [ ] Systematic comparison: EDH, LEDH, Kernel PFF
- [ ] Nonlinearity analysis
- [ ] Observation sparsity analysis  
- [ ] Dimensionality scalability
- [ ] Conditioning analysis
- [ ] Stability diagnostics (flow magnitude, Jacobian conditioning)

## 📊 Expected Outputs

### **Experimental Results**
- Flow trajectory visualizations
- Performance comparison tables
- Stability diagnostic plots
- High-dimensional marginal analysis
- Replication of key figures from papers

### **Analysis Reports**
- Method comparison analysis
- Stability assessment
- Dimensionality scalability study
- Nonlinearity handling evaluation

## 🔗 References

- **Daum(10)**: Exact particle flow
- **Daum(11)**: Local exact particle flow  
- **Li(17)**: Invertible particle flow particle filter
- **Hu(21)**: Kernel-embedded particle flow filter in RKHS
