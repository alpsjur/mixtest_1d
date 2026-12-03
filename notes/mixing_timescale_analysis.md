# Independent Dimensional Analysis of `STRUCTURE_MIXING` Mixing Timescales

**Date:** 2026-12-03  
**Repo:** `mixtest_1d`  
**Reference:** Carpenter, J. R., Merckelbach, L., Callies, U., Clark, S., Gaslikova, L., & Rippeth, T. P. (2016). *Potential Impacts of Offshore Wind Farms on North Sea Stratification*. PLoS ONE, 11(8), e0160830.

> Previous notes and sweep templates from the legacy `bodyforce.BFRC_U` setup are archived in `notes/archive/` and `templates/archive/`. This note documents an independent rebuild and test of the dimensional scaling under the current `bodyforce.mode: uniform` setup and realistic `str_a` anchors.

---

## 1. Setup Updates & Realistic Anchors

1. **Current `UV_BODYFORCE` formulation:** `configs/baseline.yaml` uses `bodyforce.mode: uniform` with target velocity `U0` and linear Rayleigh damping `BFRC_CD = 0.005 s⁻¹` (`tools/make_grd.py::build_bfrc`), applying `BFRC_CD · (U0 − u)`. Balancing this against quadratic structure drag gives the steady-state velocity:
   ```
   BFRC_CD · (U0 − u_inf) = 0.5 · CD · str_a · u_inf²
   ```
   `utils/utils.py::analytic_mixing_timescale()` was updated to solve this exact balance for `u_inf` (as well as supporting `mode: force` and legacy `BFRC_U`).
2. **Linear EOS:** `roms-related/Include/mixtest_1d.h` keeps `#undef NONLIN_EOS` so `φ(t)` has no compressibility artifact.
3. **Realistic parameter anchors (`../structure-mixing-norkyst-analysis/docs/farm_str_a.csv`):**
   - `structure.CD = 0.63`, `structure.c4 = 0.45` (paired with `c4 = 0.95` near `GLS.C1 = 1.0`).
   - 1-turbine semisubmersible `str_a ≈ 7.5e-5 m⁻¹` (realistic) vs. `7.5e-3 m⁻¹` (`100×` scaled for fast convergence).
4. **Adaptive history output:** `tools/prep_pycnocline_zt_sweep.py` scales `NHIS` for long realistic-`str_a` runs so each run writes `≤ ~240` history frames while preserving sub-step linear interpolation for `t*_mix`.

---

## 2. Theory Summary

- **Potential energy anomaly:** `φ(t) = ∫₀^H [ρ_mix − ρ(z,t)] g z dz`, with `z` upward from the seabed and `ρ_mix = ρ_mix(0)` (conserved to `≤ 2.9e-8` relative error across all runs).
- **Power extraction:** `P_d = 0.5 · CD · str_a · u³`, `P_str = ρ₀ · H · P_d`.
- **Dimensionless time & mixing timescale:**
  ```
  t* = t · P_str / (g · Δρ · L²),      τ_mix = g · Δρ · L² / P_str
  ```
  comparing Carpenter et al.'s total water-column depth `L = H0` against the pycnocline length scale `L = sqrt(z_t · (H0 − z_t))`.

---

## 3. Pilot Comparison: Realistic vs. 100× Scaled `str_a`

Template: `templates/pilot_str_a_sweep.yaml` (`H0 = 150 m`, `temp_zt = 45 m`, `temp_dT = 10 °C`, `CD = 0.63`, `c4 = 0.45`, `U0 = 0.2 m/s`, `2` runs).

| Run | `str_a` (m⁻¹) | `τ_mix` theory (d) | `τ_mix` diag (d) | `P_str` diag (W m⁻²) | `t*_mix` (`H0`) | `t*_mix` (pycnocline) | `ρ_mix` rel. err |
|---|---|---|---|---|---|---|---|
| `pilot_stra7.5e-05` | `7.5e-5` (realistic) | 153.925 | 153.925 | `2.898e-2` | 0.4694 | 2.2351 | `2.33e-8` |
| `pilot_stra0.0075` | `7.5e-3` (100× scaled) | 1.971 | 1.971 | `2.263e+0` | 0.4887 | 2.3273 | `2.33e-8` |

- `τ_mix_diagnostic` matches `τ_mix_theory` to `< 0.01%` in both regimes.
- The `φ*(t*)` curves agree to **RMSE = 0.0128** (max difference `0.0389`), confirming that `100×` `str_a` scaling preserves the dimensionless collapse.

![Pilot collapse (pycnocline length scale)](../figures/mixing_timescale_collapse_pilot_str_a_pycnocline.png)

---

## 4. Sweep 1: Unified Dimensional & Pycnocline-Depth Scaling (128 runs)

Template: `templates/dimensional_scaling_sweep.yaml` (`str_a = 7.5e-3 m⁻¹`):
- `8` `(H0, temp_zt)` pairs: `H0 = 75 m` (`temp_zt ∈ {25, 35, 45, 55} m`) and `H0 = 150 m` (`temp_zt ∈ {25, 45, 75, 115} m`)
- × `CD ∈ {0.63, 1.26}` × `temp_dT ∈ {5.0, 10.0}` × `U0 ∈ {0.1, 0.2}` × `c4 ∈ {0.45, 0.95}`.

### Numerical & power-balance checks (all 128 runs)
- `max |τ_mix_diag − τ_mix_theory| / τ_mix_theory = 1.49e-7`
- `max |ρ_mix(t) − ρ_mix(0)| / |ρ_mix(0)| = 2.88e-8`
- `max |φ*(t_end)| = 5.86e-6`

### Length-scale collapse comparison (`CV = std / mean` of `t*_mix`)

| Length scale `L` | `c4 = 0.45` (mean ± std, CV) | `c4 = 0.95` (mean ± std, CV) |
|---|---|---|
| `H0` (water-column depth) | `0.4839 ± 0.0808` (**0.1670**) | `0.6146 ± 0.1047` (**0.1704**) |
| `sqrt(z_t · (H0 − z_t))` (pycnocline) | `2.3064 ± 0.1530` (**0.0663**) | `2.9299 ± 0.2288` (**0.0781**) |
| `min(z_t, H0 − z_t)` | `5.5382 ± 3.0566` (0.5519) | `7.0399 ± 3.9127` (0.5558) |
| `max(z_t, H0 − z_t)` | `1.2426 ± 0.6031` (0.4853) | `1.5771 ± 0.7635` (0.4841) |
| `2·z_t·(H0 − z_t) / H0` (harmonic) | `2.8484 ± 0.6836` (0.2400) | `3.6192 ± 0.8882` (0.2454) |

Using the pycnocline length scale `L = sqrt(z_t · (H0 − z_t))` reduces the spread in `t*_mix` by **~2.2–2.5×** across all 128 runs, while every other candidate length scale performs worse than `H0`. Residual ~6–8% spread under `L = sqrt(z_t · (H0 − z_t))` comes mainly from a mild `U0`/`temp_dT` trend (e.g. at `c4 = 0.45`: `U0 = 0.1 → 2.204 ± 0.075` vs. `U0 = 0.2 → 2.409 ± 0.142`).

![Dimensional scaling collapse: H0](../figures/mixing_timescale_collapse_dimensional_scaling_H0.png)
![Dimensional scaling collapse: pycnocline](../figures/mixing_timescale_collapse_dimensional_scaling_pycnocline.png)

---

## 5. Sweep 2: Fine `c4` Dependence (22 runs)

Template: `templates/c4_scaling_sweep.yaml` (`c4 ∈ {0.10, 0.25, 0.45, 0.65, 0.80, 0.875, 0.925, 0.95, 0.975, 0.99, 1.00}` crossed with `(H0, temp_zt) ∈ {(75, 35), (150, 45)}`, `CD = 0.63`, `temp_dT = 10.0`, `U0 = 0.2`, `str_a = 7.5e-3`).

| `c4` | `t*_mix` (`H0=75, z_t=35`) | `t*_mix` (`H0=150, z_t=45`) | Ratio |
|---|---|---|---|
| 0.100 | 2.1561 | 2.2765 | 1.0559 |
| 0.250 | 2.1696 | 2.2943 | 1.0575 |
| 0.450 | 2.1958 | 2.3273 | 1.0599 |
| 0.650 | 2.2483 | 2.3862 | 1.0613 |
| 0.800 | 2.3243 | 2.4788 | 1.0665 |
| 0.875 | 2.4162 | 2.5816 | 1.0684 |
| 0.925 | 2.6051 | 2.7456 | 1.0539 |
| 0.950 | 2.7962 | 2.9341 | 1.0493 |
| 0.975 | 3.0370 | 3.1928 | 1.0513 |
| 0.990 | 3.2135 | 3.3801 | 1.0519 |
| 1.000 | 3.3489 | 3.5192 | 1.0509 |

- **Separability:** The geometry ratio `t*_mix(150, 45) / t*_mix(75, 35)` stays nearly constant (`1.049–1.068`) across the entire `c4 ∈ [0.10, 1.00]` range.
- **Smooth accelerating curve:** `t*_mix` rises mildly from `c4 = 0.10` to `0.80` (~8–9%) and then accelerates smoothly as `c4 → GLS.C1 = 1.0` (`~2.80–2.93` at `c4 = 0.95`, `~3.35–3.52` at `c4 = 1.00`).

![c4 scaling sensitivity (pycnocline)](../figures/mixing_timescale_sensitivity_c4_scaling_pycnocline.png)
![c4 scaling collapse (pycnocline)](../figures/mixing_timescale_collapse_c4_scaling_pycnocline.png)

---

## 6. Scaling by `A(c4)` & Universal Collapse Across All 152 Runs

Fitting the archived `A(c4)` model (`analysis/predict_pea.py --fit`) to the 22-run `c4_scaling` sweep gives:

```
A(c4) = a0 + a1·c4 + a2·c4² + a3·c4^n
a0 = 2.209444,  a1 = 0.042438,  a2 = 0.184260,  a3 = 1.010145,  n = 16.076154
```

Fit RMSE = `0.00994` (`0.373%` relative RMSE). Rescaling dimensionless time by `A(c4)` (`x = t* / A(c4)` using `L = sqrt(z_t · (H0 − z_t))`) collapses all 152 runs (across all `c4 ∈ [0.10, 1.00]`, `H0`, `temp_zt`, `CD`, `temp_dT`, `U0`, and `str_a`) onto a single curve:

| Normalization | 128-run `dimensional_scaling` (mean ± std, CV) | All 152 runs (mean ± std, CV) |
|---|---|---|
| `L = H0` | `0.5493 ± 0.1141` (**0.2077**) | `0.5572 ± 0.1143` (**0.2052**) |
| `L = sqrt(z_t · (H0 − z_t))` | `2.6181 ± 0.3675` (**0.1404**) | `2.6205 ± 0.3777` (**0.1441**) |
| `L = sqrt(z_t · (H0 − z_t))` + `A(c4)` | `1.0214 ± 0.0741` (**0.0726**) | `1.0181 ± 0.0693` (**0.0681**) |

Overall, combining the pycnocline length scale with `A(c4)` reduces the spread in dimensionless mixing-completion time by **~3.0×** relative to `L = H0` (from `CV = 0.205` to `0.068`). Fitting the universal shape function `S(x) = 1 − I_x(a, b)` across all 152 runs (`a = 0.9547, b = 0.8943`, bin-mean `RMSE = 1.26%`) and validating `predict_phi()` against all 152 time series gives:
- Relative RMSE: mean `1.33%`, median `1.14%`, max `4.87%`
- `R²`: mean `0.9961`, median `0.9979`, min `0.9612`

![Universal collapse with pycnocline length scale and A(c4) scaling](../figures/mixing_timescale_collapse_all_A_c4_scaled.png)

---

## 7. Reproduction Commands

```bash
# Pilot (2 runs)
python tools/prep_pycnocline_zt_sweep.py templates/pilot_str_a_sweep.yaml
python tools/run_sweep.py sweeps/pilot_str_a/manifest.yaml
python analysis/mixing_timescale.py --sweep sweeps/pilot_str_a/manifest.yaml --length-scale pycnocline --save

# Sweep 1: 128-run dimensional & pycnocline-depth scaling
python tools/prep_pycnocline_zt_sweep.py templates/dimensional_scaling_sweep.yaml
python tools/run_sweep.py sweeps/dimensional_scaling/manifest.yaml
python analysis/mixing_timescale.py --sweep sweeps/dimensional_scaling/manifest.yaml --length-scale H0 --save
python analysis/mixing_timescale.py --sweep sweeps/dimensional_scaling/manifest.yaml --length-scale pycnocline --save

# Sweep 2: 22-run fine c4 scaling
python tools/prep_pycnocline_zt_sweep.py templates/c4_scaling_sweep.yaml
python tools/run_sweep.py sweeps/c4_scaling/manifest.yaml
python analysis/mixing_timescale.py --sweep sweeps/c4_scaling/manifest.yaml --length-scale H0 --save
python analysis/mixing_timescale.py --sweep sweeps/c4_scaling/manifest.yaml --length-scale pycnocline --save
```
