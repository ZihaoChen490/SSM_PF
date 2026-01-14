# Tutorial 2.2: Differentiable Particle Filter (DPF)

- Soft resampling: `src/dpf/soft.py`, `run_dpf_soft.py`
- OT-Sinkhorn resampling: `src/dpf/ot_sinkhorn.py`, `run_dpf_ot.py`

## Quick Start
```bash
# Soft-resampling DPF
python run_dpf_soft.py

# OT-Sinkhorn DPF + sensitivity
python run_dpf_ot.py

# Compare soft / OT / Gumbel / ST-Gumbel
python ii_other_comparisons/run_dpf_compare.py
```

Figures/tables are saved under `docs/part2/2_differentiable_pf/`.

## Paper Pointers (sections/pages)
Corenflos (2021):
- Soft-resampling discussion and α mixture: page 3, “soft-resampling (SPF)” paragraph.
- OT formulation background: Section 2 “Resampling via Optimal Transport” (page 3).
- Entropy-regularized OT + Sinkhorn algorithm for differentiable resampling: Section 3.1–3.2 (pages 4–5).

Chen (2023):
- Differentiable resampling schemes overview and OT-Sinkhorn as a differentiable resampler: Section I-A (page 3).
- NF-DPF uses entropy-regularized OT resampler Rε: Section IV-D / V (page 6).
