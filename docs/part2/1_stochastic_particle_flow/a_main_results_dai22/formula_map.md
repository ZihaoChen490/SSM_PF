# Dai(2022) Example 1 — Formula Map

This note lists the **paper formulas used in Example 1** and where they appear in
`tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22/dai2022_example1.py`.

## Eq.(1)–Eq.(8) 中文概要（论文前半部分）

> 这里按论文顺序给出**作用级别**的说明（不展开推导细节）。

1) **Eq.(1)**：后验定义 \(p_1(x) \propto p_0(x)\,h(x)\)。  
   - 作用：确定“目标分布是什么”。  

2) **Eq.(2)**：直线 log‑homotopy（baseline），用 \(\lambda\in[0,1]\) 把先验过渡到后验。  
   - 作用：提供基线方法 \(\beta(\lambda)=\lambda\)。  

3) **Eq.(3)**：观测似然 / 量测模型 \(h(x)\)（或其等价定义）。  
   - 作用：定义 \(h(x)\) 是什么，后面 \(\nabla \log h\)、\(\nabla^2 \log h\) 都来自这里。  

4) **Eq.(4)**：归一化常数或等价表达（确保 \(p(x,\lambda)\) 是合法密度）。  
   - 作用：密度正确性。  

5) **Eq.(5)**：\(\alpha,\beta\) 的边界条件 \(\alpha(0)=1,\beta(0)=0,\alpha(1)=0,\beta(1)=1\)。  
   - 作用：约束 homotopy 的起点与终点。  

6) **Eq.(6)**：一般线性 log‑homotopy（\(\alpha(\lambda),\beta(\lambda)\) 版本）。  
   - 作用：允许“非直线”的路径，是 Dai(22) 的核心扩展。  

7) **Eq.(7)**：将 \(p(x,\lambda)\) 写成 \(\log p\) 的形式（用于后续求导）。  
   - 作用：把密度变为可微表达，方便进 Fokker–Planck。  

8) **Eq.(8)**：粒子流 SDE  
   \(\mathrm{d}x = f(x,\lambda)\,\mathrm{d}\lambda + q(x,\lambda)\,\mathrm{d}w_\lambda\)。  
   - 作用：这是后续所有稳定性、刚性、数值积分的核心对象。  

## Eq.(20)–Eq.(26) 中文概要（稳定性/刚性/最优控制）

20) **Eq.(20)**：一维线性随机微分方程示例（说明噪声可稳定系统）。  
21) **Eq.(21)**：Eq.(20) 的解析解，用来解释“噪声可稳定”的直觉。  
22) **Eq.(22)**：在 \(\alpha+\beta=1\) 下的 Jacobian 形式  
    \(F(\lambda)=\frac12 Q\nabla^2\log p - \frac{\dot\beta}{2}(\nabla^2\log p)^{-1}\nabla^2\log h\)。  
    - 作用：用于刚性分析与数值稳定。  
23) **Eq.(23)**：状态方程 \(\dot\beta = u(\lambda)\)。  
24) **Eq.(24)**：边界条件 \(\beta(0)=0,\beta(1)=1\)。  
25) **Eq.(25)**：最优控制目标  
    \(J=\int_0^1 \big[\tfrac12 u^2 + \mu\,\kappa_\nu(M)\big]\,\mathrm{d}\lambda\)。  
    - 作用：把“减小刚性/条件数”写成优化问题。  
26) **Eq.(26)**：最优 BVP  
    \(\beta''(\lambda)=\mu\,\partial \kappa_\nu(M)/\partial\beta\)。  
    - 作用：求解 \(\beta^*(\lambda)\) 的核心方程。  

## Core definitions (paper)

1) **Log-homotopy** (Eq. 6 in Dai):

```
log p(x,λ) = (α+β) log p0(x) + β log h(x) + const
```

- Code: implicit in how `M(β)` and `b(β)` are formed in the flow step.

2) **Boundary conditions for α,β** (Eq. 5):

```
α(0)=1, β(0)=0, α(1)=0, β(1)=1
```

- Role: define the homotopy endpoints (prior → posterior).
- Code: enforced via shooting on β with β(0)=0, β(1)=1.

3) **Tempered Hessian** (Eq. 17 / Appendix)

```
M(λ) = -∇^2_x log p(x,λ) = M0 + β(λ) Mh
```

- Code: `M0 = inv(P_prior)`; `Mh = J^T R^{-1} J` (Gauss–Newton) near top.
- Flow step: inside `stochastic_particle_flow_filter`.

4) **Stiffness/flow Jacobian** (Eq. 22 with α+β=1)

```
F(λ) = 1/2 Q ∇^2 log p  - (β˙/2) (∇^2 log p)^{-1} ∇^2 log h
```

Using `∇^2 log p = -M`, `∇^2 log h ≈ -Mh`:

```
F = -1/2 ( Q M + β˙ M^{-1} Mh )
```

- Code: in `stochastic_particle_flow_filter`:
  - `M = M0 + beta_use * Mh`
  - `P = inv(M)`
  - `F = -0.5 * (Q_flow @ M + beta_dot_use * (P @ Mh))`

5) **Linear term b(β)** (from Gaussian log posterior expansion)

```
b(β) = M0 x_prior + β J^T R^{-1} z_lin
```

- Code: `b = M0 @ x_prior + beta_use * (J_hat.T @ Rinv @ z_lin)`

6) **Mean evolution** (m = P b, m˙ = -P M˙ m + P b˙)

```
m = P b
m˙ = -P (β˙ Mh) m + P b˙
```

- Code: `m = P @ b; mdot = -P @ (beta_dot_use * Mh) @ m + P @ bdot`

7) **Constant term c(λ)** (so that f(x)=F x + c)

```
c = m˙ - F m
```

- Code: `c = mdot - F @ m`

## Flow construction & stability (paper)

8) **Fokker–Planck necessary condition** (Eq. 9):

```
∇x(∂ log p/∂λ) = -∇x div f - (∇x∇x^T log p) f - (∇x f)^T ∇x log p
                + ∇x[ (1/2p) Σ_{i,j} ∂^2(p Q_ij)/∂x_i∂x_j ]
```

- Role: condition on f and Q that guarantees p(x,λ).
- Code: not explicitly solved; Eq.10–12 provide closed form used.

9) **Drift structure** (Eq. 10–12):

```
f = K1 ∇ log p + K2 ∇ log h
K1 = 1/2 Q + (αβ˙-α˙β)/(2(α+β)) S^{-1}(∇∇log h)S^{-1}
     - (α˙+β˙)/(2(α+β)) S^{-1}
K2 = -(αβ˙-α˙β)/(α+β) S^{-1}
```

- Role: general flow for linear log-homotopy.
- Code: used implicitly via the Eq.22 specialization in Example 1.

10) **Linearization of f** (Eq. 13–14):

```
f(x,λ)=F(λ)x+b(λ)
dx~ = F(λ) x~ dλ
```

- Role: derive Jacobian and stability for differences.
- Code: implemented as `F` and `c` (with `c=b` in linear form).

11) **Lyapunov function** (Eq. 15–19):

```
M = -∇∇ log p,  V = x~^T M x~
dV/dλ = -x~^T M Q M x~ ≤ 0
```

- Role: stability of the flow; motivates SPD M.
- Code: not explicit, but motivates GN Mh and SPD assumptions.

## Stiffness mitigation (paper)

12) **Stiffness ratio**:

```
R_stiff = max |Re λ_i(F)| / min |Re λ_i(F)|
```

- Role: diagnostic in Fig.2(d).
- Code: `rstiff_from_beta`.

13) **Condition number** (κ_ν):

```
κ_ν(M) = ||M||_ν ||M^{-1}||_ν
```

- Role: optimization target proxy for stiffness.
- Code: nuclear-norm surrogate κ* used.

## Optimal homotopy (β*)

14) **Optimal control BVP** (Eq. 26–27)

```
β¨(λ) = μ ∂κ(M)/∂β,
β(0)=0, β(1)=1
```

- Code: `integrate_beta` with RHS `mu * dkappa_d_beta(b)`.
- Shooting (bisection) for β'(0): `shoot_for_beta1`.

15) **Nuclear-norm surrogate κ*** (Remark 3.2 / Eq. 28)

```
κ*(M) = tr(M) tr(M^{-1})
∂κ*/∂β = tr(Mh) tr(M^{-1}) - tr(M) tr(M^{-1} Mh M^{-1})
```

- Code: `dkappa_d_beta`.

16) **Minimum-energy special case** (Remark 3.1):

```
μ=0 ⇒ β*(λ)=λ
```

- Role: sanity check; reduces to straight-line homotopy.
- Code: baseline branch uses β(λ)=λ.

17) **Safeguard β*_mod** (paper “safeguard”):

```
β*_mod(λ) = β*(λ) if κ(F(β*)) ≤ κ(F(β_l))
            β_l(λ) otherwise
```

- Role: prevent worse stiffness than baseline.
- Code: not used in current minimal script.

## Filtering outputs

18) **RMSE / tr(P)** (paper Table I)

```
RMSE = || x_hat - x_true ||
tr(P) = trace(sample covariance)
```

- Code: in `run_table1` after each run:
  - `x_est = mean(particles)`
  - `rmse = norm(x_est - true_state)`
  - `tr_P = trace(P_b / P_o)`

## Notes on approximations (as in paper)

- **Gauss–Newton Hessian** for likelihood: `Mh = J^T R^{-1} J`.
- **O(λ) solver**: `solve_ivp` (RK45) used as ode45 analog with rtol/atol.
- **Shooting method**: bisection search for β'(0) to satisfy β(1)=1.
