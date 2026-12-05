# Floating foundations (spar vs. semisubmersible): stratification erosion in 1D

**Date:** 2026-12-05
**Repo:** `mixtest_1d`
**Follow-up to:** `notes/mixing_timescale_analysis.md` (Carpenter et al. 2016 scaling, full-depth structure).
**Anchors:** `../structure-mixing-norkyst-analysis` (`docs/farm_str_a.csv`, `docs/documentation_structure_mixing_experiments.md`, `farm_profiles` of `wakeref`).

> Written from an autonomous overnight session; nothing here has been reviewed by a human yet. Section 9 lists the things I would check first.

---

## 1. Questions

1. With realistic foundation geometries and **realistic** `str_a` (no 100x inflation), how much stratification does a spar or a semisub erode in a fixed window (3 / 15 / 30 d)?
2. How does this depend on pycnocline depth `z_t`, stratification strength `Δρ`, and current speed?
3. Does the Carpenter-style dimensional scaling carry over to partial-depth structures?
4. How does vertical shear (surface-intensified current, same depth-mean speed) change the spar/semisub comparison?

## 2. Setup

| | Spar | Semisub |
|---|---|---|
| Geometry (Norkyst docs) | 1 cylinder, 20 m dia. | 4 cylinders x 12.375 m |
| Frontal width | 20 m | 49.5 m |
| Draft (nominal / discrete in model) | 130 m / 124.99 m | 25 m / 26.23 m |
| 1-turbine `str_a` (m^-1) | 3.0e-5 | 7.5e-5 |
| Farm-average `str_a` (m^-1) | ~4.2e-6 | ~1.05e-5 |

- `H0 = 200 m`, `N = 40`, `CD = 0.63`, `c4 = 0.45`, `temp_ht = 5 m` (sharp pycnocline so the `tanh` tail does not leak into the semisub layer), GEN closure, linear EOS, `DT = 40 s`, hourly output.
- **Fixed 30-day runs** (`NTIMES = 64800`). Every metric is read off the same time series at fixed days.
- Every structure run has a matched `str_a = 0` control (`wakeref`) with identical background. All "structure-induced" quantities are `wakeref - run`. This removes background diffusivity (`AKT_BAK`) and, in Sweep 2, ambient shear mixing.
- Volume-mean density is conserved to <= 4.1e-8 (relative) in all 254 runs.
- Draft is represented as a step function: `str_a` is constant down to `depth_zero_below` and zero below. Because the vertical grid is discrete, the effective drafts differ from nominal by +4.9 % (semisub) and -3.9 % (spar). `utils.partial_depth_power_estimate()` and `compute_Pd()` use the discrete layers, so diagnostics are consistent with ROMS.

### Parameter ranges (from Norkyst `wakeref` farm profiles, Feb-Aug 2022)

| Quantity | Norkyst (6 farms) | Swept here |
|---|---|---|
| Pycnocline depth when stratified (p10 / p50 / p90) | 3-12 / 7-30 / 20-89 m | `z_t` = 12, 20, 25, 35, 50, 80 m (Sweep 1); 12, 25, 40, 70 m (Sweep 2) |
| Top-bottom `Δσ0` (p50 / p90) | 0.07-2.1 / 0.2-4.0 kg m^-3 | `Δρ` = 0.35, 1.05, 3.0 kg m^-3 (`temp_dT` = 2, 6, 17.2) |
| 3-hourly speed, 0-25 m (p50 / p90) | 0.13-0.26 / 0.20-0.42 m/s | `U0` = 0.15, 0.25 m/s (uniform); depth-mean 0.20 (shear) |
| Speed ratio u(0-25)/u(25-130) (p50 / p90) | 1.1-1.5 / 1.2-2.4 | r = 1.0, 1.4, 2.0 |

Caveat: the ranges are farm-wide 3-hourly statistics. `Δσ0` is computed as max-min of the farm-mean profile over 0-200 m, so it is not exactly a pycnocline jump. I used them as plausible brackets, not as a fit.

## 3. Code and infrastructure changes

- `utils/utils.py`: `resolve_str_a_field()`, `compute_Pd()` now reads `str_a(z)` from the grid file (falls back to `depth_zero_below`), so `compute_Pstr()` is correct for partial-depth structures. Full-depth behaviour unchanged. New `partial_depth_power_estimate(cfg)`: layer-by-layer steady drag/body-force balance, returns `Pstr`, effective draft, `L_pyc`, etc. `analytic_mixing_timescale()` is untouched.
- `tools/run_sweep.py`: `--jobs N` runs ROMS concurrently with staggered starts and a sequential retry of failures. The old note (`archive/c2_c4_closure_dependence.md`) warned about a start-up race on `varinfo.yaml`; with a 2 s stagger and 6 jobs I saw **0 failures in 254 runs**. I did not investigate the root cause, so this is mitigation, not a proof. Default remains `--jobs 1`.
- `tools/prep_floating_foundation_sweeps.py`, `templates/floating_*_sweep.yaml`, `configs/variants/floating_foundations.yaml`, `analysis/floating_foundation_analysis.py`.
- New test `tests/test_STRUCTURE_PRODUCTION_PARTIAL.py` (+ variant): 25 m structure in unstratified water, GEN closure; `Pd = 0` below the draft, domain-integrated dissipation matches `Pd` to 1.02 %, `compute_Pstr` matches `partial_depth_power_estimate` to 0.03 %. All 6 tests pass (section 8).
- The old test `test_STRUCTURE_PRODUCTION` still passes (1.1 %).

## 4. Sweep 0: does realistic `str_a` collapse onto scaled `str_a`? (20 runs)

`H0 = 200`, `Δρ = 1.05`, `U0 = 0.2`, `z_t` = 20 and 50 m, str_a scale x0.14 (farm-average equivalent, 214 d), x1 (30 d), x10 (3 d), x100 (0.5 d), each with `wakeref` controls at 30 d and 214 d.

![pilot](../figures/floating_pilot_stra_collapse.png)

RMSE of `phi*_corr(t*)` against the 1-turbine curve (`sweeps/floating_pilot_stra/summary_metrics.csv`):

| | x0.14 | x10 | x100 |
|---|---|---|---|
| Spar, `z_t` = 20 | 0.0013 | 0.0078 | 0.038 |
| Spar, `z_t` = 50 | 0.0006 | 0.0019 | 0.011 |
| Semisub, `z_t` = 20 | 0.0013 | 0.0003 | 0.0018 |
| Semisub, `z_t` = 50 | 0.0006 | 0.0002 | 0.0009 |

- **Farm-average and 1-turbine `str_a` collapse essentially perfectly** once `wakeref` is subtracted. Without subtraction, the 214-d run drifts: background diffusion removes 1.08 % (z_t = 20) / 0.52 % (z_t = 50) of PEA by itself.
- x10 is fine. **x100 starts to deviate for the spar** (RMSE 0.038 at `z_t` = 20): the velocity jump across the draft base reaches 3.0-3.6e-3 m/s (vs 6e-5 m/s for 1-turbine). The semisub is much less affected.
- In the figure, the full-depth universal curve (`predict_pea.py`, purple) is *slower* than the spar (which erodes faster per unit `t*`) and *faster* than the semisub, most strongly for the semisub with `z_t` > draft. The full-depth law does not transfer to partial-depth structures; this is expected, not a failure of the collapse.
- Consequence: all main sweeps use realistic 1-turbine `str_a`. Results for farm-average `str_a` follow by scaling time with `str_a * t` (valid in the regime tested, 0.14x; not tested for the sheared profiles).

## 5. Sweep 1: uniform flow (108 runs)

3 structures x 6 `z_t` x 3 `Δρ` x 2 `U0`. Table values are 15-day structure-induced erosion (whole column, % of initial PEA), `Δρ = 1.05`.

| `z_t` (m) | Spar, 0.15 m/s | Semisub, 0.15 | Spar, 0.25 | Semisub, 0.25 |
|---|---|---|---|---|
| 12 | 13.6 | 6.4 | 62.5 | 18.1 |
| 25 | 6.8 | 2.6 | 31.3 | 8.4 |
| 50 | 3.7 | 0.7 | 17.0 | 2.7 |
| 80 | 2.7 | 0.3 | 12.1 | 1.2 |

(From `sweeps/floating_uniform/summary_metrics.csv`; check the file for all values.)

![15-day erosion](../figures/floating_uniform_15d_pea_regimes.png)

### 5.1 Main findings

1. **Realistic `str_a` gives modest erosion in 15 days** except for strong current + weak stratification. At 0.15 m/s and `Δρ >= 1`, a single-turbine column loses roughly 0.1-14 % of its PEA in 15 d (over all 72 structure runs the 15-d loss spans 0.1-100 %). Because erosion is roughly linear in time and in `str_a` in this regime, the farm-average `str_a` (~7x smaller) gives ~7x less per day.
2. **Strong dependence on current speed** (as expected from `Pd ~ u^3`): going from 0.15 to 0.25 m/s increases `Pstr` by 4.6x (spar 0.0041 -> 0.0189 W m^-2; semisub 0.0021 -> 0.0099) and erosion by about the same factor.
3. **Whole-column PEA favors the spar in every uniform-flow case** (none of the 36 pairs has semisub >= spar). At `Δρ` = 1.05, 0.25 m/s, the spar/semisub ratio of `ΔPEA_200` is 3.4x at `z_t` = 12 m, 3.7x at 25 m, 6x at 50 m and 10x at 80 m. The gap is smallest for the strongest stratification and shallowest pycnocline (bottom row of the figure).
4. **The semisub stalls when `z_t` > draft.** Overall 32 of the 72 structure runs never reach 10 % loss in 30 d; these are mostly semisub runs with `z_t` >= ~25-35 m and `Δρ` >= 1 (see first panel of the `t10` figure). Erosion is slowed because the structure-produced TKE is confined to the upper 26 m, and strong `N^2` at the interface blocks downward diffusion (see mechanism figure, where TKE for the semisub falls to the floor value 1e-8 below ~45 m).
5. **The spar spends most of its drag below the pycnocline.** At `z_t` = 20 m, ~84 % of the spar's drag layer (by thickness) is below the pycnocline. Hypothesis (not tested): its mixing efficiency per unit power is still higher than the semisub's at `z_t` > 25 m because the deep TKE can erode the interface from below, whereas the semisub's TKE is cut off at its draft.

![vertical mechanism](../figures/floating_profiles_vertical_mechanism.png)

### 5.2 Metric reversal: what you measure matters

Whole-column PEA (`PEA_200`) favours the spar. **Upper-ocean PEA (`PEA_50`, same definition as the Norkyst `pea50`) and surface temperature favour the semisub** when `z_t` is within its reach:

| Day 15, `Δρ` = 1.05, 0.25 m/s | `z_t` = 12 | `z_t` = 20 | `z_t` = 25 | `z_t` = 35 |
|---|---|---|---|---|
| `ΔPEA_200`, semi/spar | 0.29 | 0.29 | 0.27 | 0.22 |
| `ΔPEA_50`, semi/spar | 1.34 | 1.58 | 1.64 | 1.92 |
| `-ΔSST`, semi/spar | 1.07 | 1.22 | 1.14 | 0.84 |

(`ΔPEA_200` from `dPEA_15d_Jm3`, `ΔPEA_50` from `dPEA50_15d_Jm3`; both in `summary_metrics.csv`.)

![metric reversal](../figures/floating_pea50_vs_pea200_metric_reversal.png)

Interpretation: PEA depends on the integration depth. Mixing that happens entirely in the top 26 m (semisub) removes PEA relative to a 50 m reference very effectively but barely changes the 200 m column. The spar's deep mixing mostly moves buoyancy over a much larger column. For comparison with the Norkyst `pea50`/`pea150` products, `PEA_50` is the natural metric; for the full water column or for ecosystem effects, it is not obvious which is more relevant. I recommend reporting both. Also note that `PEA_50` is partly self-referential: when `z_t` is at 50 m, the 0-50 m slab sits entirely above the pycnocline and the spar/semisub values converge, and for `z_t` = 80 m `PEA_50` is ~0 by construction (the figure shows zero; `loss50` percentages for those rows are meaningless and are noisy in the CSV).

### 5.3 Scaling

![t10 and efficiency](../figures/floating_uniform_t10_and_efficiency.png)

- Define `Γ = (d(Δφ_str)/dt) / P_str`, the PEA gained per unit power extracted, over days 0.5-2.5 (before saturation; runs with >25 % loss by day 3 excluded). With `d_eff` the discrete draft, **both structures lie on one curve in `z_t/d_eff`**:

  `Γ(z_t/d) ≈ 0.29 / (1 + ((z_t/d)/1.44)^p)` (`R² = 0.963`; I did not store `p` in this note, read it from the figure legend or re-run the fit in `analyze_uniform`).

  `Γ` is ~0.29 for `z_t/d` << 1 (spar-like regime) and falls steeply beyond `z_t/d` ~ 1. I have not compared this `Γ` to the full-depth value from `mixing_timescale_analysis.md`.
- The dimensionless 10 % time `t*_10 = t_10 * P_str / (g Δρ L_pyc²)` follows `0.161 [1 + (z_t/(0.92 d))^1.76]` (`R² = 0.970`, N = 40 runs that reached 10 %). The plateau 0.16 is lower than the full-depth value (0.226 from `shape_function` at S = 0.9), meaning early erosion is *faster* in t* than the universal full-depth curve. This is not a contradiction: the full-depth curve is a fit to the whole 0-95 % decay, not the first 10 %.
- **Caveat on fit quality:** the fits mix two structures with only 4-6 distinct `z_t/d` values each, and the efficiency fit has large scatter for the semisub at `z_t/d` < 1 (error bars in the figure, from the 3 `Δρ` x 2 `U0` combinations). The functional form (Hill-type) is chosen for convenience, not derived. Do not extrapolate beyond `z_t/d` ~ 3 or to other closures.

## 6. Sweep 2: surface-intensified shear at fixed depth-mean speed (126 runs)

Profile: `u(z) = u_deep + (u_surf - u_deep) exp(-z/h_s)`, solved on the discrete model grid so that the dz-weighted mean over 0-200 m is exactly 0.20 m/s and `u(0-25)/u(25-130) = r`. Main set: `h_s` = 35 m, r = 1.0 / 1.4 / 2.0, `z_t` = 12, 25, 40, 70 m, 3 `Δρ`. Sensitivity set: `h_s` = 20 and 50 m (r = 1.4, `Δρ` = 1.05, `z_t` = 12, 25, 40 m).

| r | `u_surf` | `u_deep` | `Pstr` spar (W m^-2) | `Pstr` semisub |
|---|---|---|---|---|
| 1.0 | 0.200 | 0.200 | 0.0097 | 0.0051 |
| 1.4 | 0.319 | 0.175 | 0.0130 | 0.0136 |
| 2.0 | 0.493 | 0.138 | 0.0225 | 0.0352 |

Matched depth-mean speed implies that **power extracted by the semisub increases 2.7x (r = 1.4) and 6.9x (r = 2.0)**, versus 1.3x and 2.3x for the spar. At r = 1.4 the two structures extract the same power (0.0130 vs 0.0136); at r = 2.0 the semisub extracts more.

![shear comparison](../figures/floating_shear_comparison.png)

### 6.1 Results (`Δρ` = 1.05, day 15; ratios semisub/spar)

| r | `z_t` | `ΔPEA_200` | `ΔPEA_50` | `-ΔSST` | wakeref loss at 15 d |
|---|---|---|---|---|---|
| 1.0 | 12 | 0.39 | 1.8 | 1.6 | 0.1 % |
| 1.0 | 25 | 0.32 | 1.9 | 1.5 | 0.06 % |
| 1.0 | 40 | 0.21 | 2.6 | 0.8 | 0.04 % |
| 1.4 | 12 | 0.61 | 1.1 | 1.0 | 1.4 % |
| 1.4 | 25 | 0.62 | 1.6 | 1.1 | 0.9 % |
| 1.4 | 40 | 0.53 | 1.0 | 0.9 | 1.3 % |
| 2.0 | 12 | 0.82 | 0.7 | 0.9 | **64 %** |
| 2.0 | 25 | 0.85 | 1.0 | 0.9 | **30 %** |
| 2.0 | 40 | 0.76 | 1.0 | 0.8 | **28 %** |

### 6.2 Main findings

1. **Shear closes much of the whole-column gap.** `ΔPEA_200` semisub/spar at `z_t` = 25 m rises from 0.32 (uniform) to 0.62 (r = 1.4, near Norkyst median) and 0.85 (r = 2.0, near p90). With `Δρ` = 3 at r = 2.0, the semisub is ~1.1x the spar for `z_t` = 12-25 m (0.93 at 40 m, 0.68 at 70 m; panel c). This tests the intuition from the archived `shear_geometry_interaction.md`, now with realistic `str_a`, equal depth-mean speed, and a matched `wakeref`.
2. **Spar erosion changes only modestly with shear** (15 d at `z_t` = 25: 18.0 -> 24.3 -> 40.2 J m^-3 for r = 1.0 / 1.4 / 2.0 at `Δρ` = 1.05), while the semisub's goes 5.7 -> 15.0 -> 34.2, i.e. 6x.
3. **The efficiency per unit power drops under shear** for both structures (the figure's left panel), mostly because the added `Pstr` is spent where the flow is fast and the structure is shallow. I haven't separated this from the confounding in (4).
4. **Ambient shear mixing makes r = 2.0 hard to interpret.** The `wakeref` run (no structure) loses 6-100 % of its PEA in 15 d for r = 2.0 (and 0.3-5.5 % for r = 1.4, 0.03-0.12 % for r = 1.0), purely from the shear in the target profile and the GEN closure. Whenever the `wakeref` is nearly mixed, `wakeref - run` is bounded by what is left, so structure-induced values saturate or go to 0 (e.g. semisub/spar for `z_t` = 12, `Δρ` = 0.35 is 0/0). The strongest result at r = 2.0 are therefore the `Δρ` = 3 rows where the background survives. Overall, **r = 2.0 with a 5 m thick pycnocline is a case where background shear mixing is as large as the structure effect, and the subtraction assumes the two are additive, which was not tested.**
5. **The sign of the `PEA_50` and SST comparison changes with shear.** For r = 1.0 the semisub is better than the spar for `PEA_50` and SST at `z_t` <= 25 m; for r = 2.0 it is neutral or slightly worse at `z_t` = 12 m (0.7-0.9), ; my guess (untested) is that the spar's drag also covers the upper 26 m, so the semisub's edge comes only from its 2.5x higher `str_a` there, and the added shear power in that layer does not change this ratio.
6. **Sensitivity to decay scale** (right panel of the second figure): changing `h_s` from 20 to 50 m (at fixed r and mean speed) changes the 15-d `ΔPEA_200` by 8 % (`z_t` = 12), 17 % (25), 22 % (40) for the spar, and by 8 %, 5 %, 14 % for the semisub. The ordering spar > semisub in whole-column PEA is unchanged. Direction of the `h_s` effect differs: for the spar `ΔPEA_200` increases with `h_s`; for the semisub at `z_t` = 12 m it decreases (16.0 / 15.2 / 14.8 J m^-3 for `h_s` = 20 / 35 / 50 m).

![shear efficiency and h_s](../figures/floating_shear_efficiency_and_hs.png)

## 7. Answers to the original questions and recommendations

1. **Realistic `str_a`**: workable. 30-day runs at realistic 1-turbine `str_a` show 0.1-100 % 15-day erosion depending mostly on current speed, `Δρ` and `z_t`. Farm-average `str_a` equals 1-turbine with time stretched (checked up to 214 d for uniform flow only). Always subtract a matched `wakeref`.
2. **Fixed window instead of `t_10`**: both are useful. The fixed 15-day number is what you can compare directly to a residence time; `t_10` is unreliable (censored) for the semisub when `z_t` > ~30 m, and 32 of 72 uniform-flow structure runs never reach 10 %.
3. **Metric choice** (PEA depth range, SST) can reverse the ranking of spar vs. semisub. For the regional model, compare like with like: use `pea50`/`pea150` from Norkyst, not whole-column 1D PEA.
4. **Depth-mean matching for shear** is reasonable but it is not neutral: it gives the semisub 2.7-6.9x more power. This is a feature of surface-intensified real flow, not an artefact, but it means shear results are an effect of both a power increase and a vertical redistribution of that power. A fixed-`Pstr` comparison is the clean way to separate the two; I did not do that.
5. **Where the 1D set-up is least trustworthy**: `r = 2.0` with strong ambient mixing (see 6.2.4), `z_t` = 80 m for the semisub (differences are tiny, within what numerical background mixing might produce), and any case with > 50 % erosion where the pycnocline is mixed away and the "thin interface" assumption fails.

## 8. Verification

- `python tests/run_tests.py` (after all code changes): 6/6 pass, including the new `test_STRUCTURE_PRODUCTION_PARTIAL`. Note the runner reuses existing `runs/test_*` outputs; the 5 original tests were not re-simulated after the changes (they do not use the modified `compute_Pd`).
- Pilot: `Pstr_diag` agrees with `partial_depth_power_estimate` to < 0.01 % for 1-turbine and farm-average, < 0.5 % for x10, and 0.5-4.3 % for x100 (the semisub is the worst case); I did not check the cause.
- Mass conservation: max relative error of volume-mean density is 1.1e-8 (pilot), 4.1e-8 (uniform), 4.1e-8 (shear).

## 9. Open issues / things to check

- `analyze_uniform` and `analyze_shear` were not exercised on a failed/partial sweep.
- Fit parameters (`Γ`, `t*_10`) are not stored in a file; the Hill exponent for `Γ` is only in the figure legend. A fixed-`Pstr` shear comparison (section 7.4) and an additivity test for r = 2.0 are not done.
- The shear results use `bodyforce.mode: profile` with Rayleigh damping `BFRC_CD = 0.005 s^-1`; below the semisub the target profile differs between r values, which is part of the design, but I did not check the realised velocity profile against the target for the structure runs (the `du_draft_step` diagnostic is written for the pilot only).
- Horizontal grid `10x12` left unchanged (as requested).
- `CD = 0.63` and `c4 = 0.45` are kept from the Norkyst runs and not varied here; the sensitivity from `mixing_timescale_analysis.md` (`c4` dependence) is expected to carry over but is untested for partial-depth structures.
- Nothing here tests turbulence from wind or waves, rotation, horizontal advection, or the wake of the structure (1D only).

## 10. Reproduction

```bash
python tools/prep_floating_foundation_sweeps.py --all
python tools/run_sweep.py sweeps/floating_pilot_stra/manifest.yaml --jobs 6
python tools/run_sweep.py sweeps/floating_uniform/manifest.yaml    --jobs 6
python tools/run_sweep.py sweeps/floating_shear/manifest.yaml      --jobs 6
python analysis/floating_foundation_analysis.py --all   # CSVs in sweeps/*/summary_metrics.csv, figures/floating_*.png
python tests/run_tests.py
```

Total: 254 runs (20 + 108 + 126), all `returncode = 0`.
