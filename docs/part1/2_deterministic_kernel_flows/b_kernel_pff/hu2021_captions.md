# Hu(2021) PFF Comprehensive Analysis Captions

## Row 1: Kernel Implementation Comparison

### Subplot A: Scalar Kernel Implementation
**Caption**: Visualization of scalar kernel implementation. The contour shows the kernel values $k(x,z) = \exp(-\frac{1}{2}(x-z)^T A^{-1}(x-z))$ where all dimensions share the same kernel value. Red dots represent particles. This traditional approach applies uniform repulsion force to all dimensions, leading to observation dimension collapse in high-dimensional sparse observation scenarios.

### Subplot B: Diagonal Matrix-Valued Kernel Implementation  
**Caption**: Visualization of diagonal matrix-valued kernel implementation. The contour shows dimension-specific kernel values $\kappa^{(a)}(x^{(a)},z^{(a)}) = \exp(-\frac{1}{2}\alpha\frac{(x^{(a)}-z^{(a)})^2}{(\sigma^{(a)})^2})$ where each dimension has independent kernel parameters. The observed dimension ($x_2$) has a narrower kernel ($\sigma_2=0.3$) compared to the unobserved dimension ($x_1$, $\sigma_1=1.0$), enabling stronger repulsion in observed dimensions.

### Subplot C: Hu(2021) Algorithm Comparison
**Caption**: Quantitative comparison of observation dimension diversity between scalar kernel (0.26) and diagonal matrix-valued kernel (1.0). The diagonal kernel shows 74% improvement in maintaining particle diversity in observed dimensions, demonstrating its effectiveness in preventing observation dimension collapse as predicted by Hu(2021) theory.

## Row 2: Hu(2021) Fig.2 Reproductions

### Subplot D: Matrix-Valued Kernel (Similar Convergence Rates)
**Caption**: Repulsion force field for matrix-valued kernel when both dimensions converge at similar rates (Hu(2021) Fig.2a). Black dots are particles, black arrows show repelling forces from kernel divergence $\nabla_{x_j} \cdot K(x_i, x_j)$. Both dimensions show balanced repulsion forces, maintaining particle diversity. The matrix-valued kernel provides appropriate repulsion in both observed and unobserved dimensions.

### Subplot E: Scalar Kernel (Similar Convergence Rates)
**Caption**: Repulsion force field for scalar kernel when both dimensions converge at similar rates (Hu(2021) Fig.2b). The scalar kernel applies uniform repulsion across all dimensions using $\nabla_{x_j} k(x_i, x_j) = -A^{-1}(x_i-x_j)k(x_i,x_j)$. In this balanced scenario, both kernels perform similarly, but the scalar kernel lacks dimension-specific control.

### Subplot F: Matrix-Valued Kernel (Fast Observed Convergence)
**Caption**: Repulsion force field for matrix-valued kernel when observed dimension converges faster than unobserved dimension (Hu(2021) Fig.2c). The matrix-valued kernel provides stronger repulsion in the observed dimension ($x_2$) through $\frac{\partial}{\partial x_j^{(2)}}\kappa^{(2)} = \frac{\alpha}{(\sigma^{(2)})^2}(x_i^{(2)}-x_j^{(2)})\kappa^{(2)}$, preventing particle collapse while maintaining diversity in the unobserved dimension ($x_1$).

## Row 3: Hu(2021) Fig.3 Reproductions + Analysis

### Subplot G: Scalar Kernel (Fast Observed Convergence)
**Caption**: Repulsion force field for scalar kernel when observed dimension converges faster (Hu(2021) Fig.2d). The scalar kernel shows weak repulsion in all directions due to uniform kernel scaling, causing particles to collapse toward the posterior mode in the observed dimension. This demonstrates the collapse problem that Hu(2021) addresses with matrix-valued kernels.

### Subplot H: Matrix-Valued Kernel Marginals
**Caption**: Prior and posterior marginal distributions for unobserved component $x^{(19)}$ using matrix-valued kernel (Hu(2021) Fig.3a). Gray histogram shows prior distribution, green histogram shows posterior distribution. The matrix-valued kernel maintains reasonable diversity in the posterior distribution, preventing over-collapse through dimension-specific repulsion forces.

### Subplot I: Scalar Kernel Marginals  
**Caption**: Prior and posterior marginal distributions for observed component $x^{(20)}$ using scalar kernel (Hu(2021) Fig.3b). Gray histogram shows prior distribution, blue histogram shows posterior distribution. The scalar kernel causes severe collapse in the observed dimension, demonstrating the observation dimension collapse problem that Hu(2021) matrix-valued kernel solves.

## Key Findings Summary
- **Observation Dimension Collapse**: Scalar kernel causes particles to collapse into lines in observed dimensions due to uniform repulsion
- **Diagonal Kernel Solution**: Matrix-valued kernel prevents collapse by providing dimension-specific repulsion $\frac{\alpha}{(\sigma^{(a)})^2}(x^{(a)}-x'^{(a)})\kappa^{(a)}$
- **Performance Improvement**: 74% improvement in observation dimension diversity
- **Theoretical Validation**: Results match Hu(2021) theoretical predictions and experimental findings
- **Mathematical Foundation**: Implementation follows Hu(2021) Eq.(6), Eq.(21), and Eq.(23) exactly
