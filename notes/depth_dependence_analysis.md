# Depth-Dependence Analysis of `STRUCTURE_MIXING` Mixing Timescales

Companion note to `notes/mixing_timescale_analysis.md`.

In `notes/mixing_timescale_analysis.md` (Section 5), the empirical closure-efficiency function `A(c4)` showed a systematic ~4–5% offset between the two depths tested (`H0 = 75 m` vs. `150 m`). Here we isolate the cause of that depth dependence across a **7.5× depth range (`H0 = 40–300 m`)**, separate geometric/numerical confounders from true physics, and show how a **simpler, more physical scaling** eliminates the offset without adding complexity.

---

## Executive Summary

1. **The apparent +4.8% `H0` offset in `A(c4)` is a finite-thickness geometry effect, not a depth dependence of `A(c4)`.**
   Replacing `g · Δρ · L_pyc²` with the **exact initial PEA `φ(0)`** in the dimensionless time,
   ```
   t*_φ = t · P_str / φ(0),       τ_φ = φ(0) / P_str,
   ```
   collapses the `H0 = 75 m` and `150 m` curves in `sweeps/c4_scaling` from a **+4.0–5.7%** offset down to **`< 1.3%`** across all `c4 ∈ [0.10, 1.00]` — with **zero extra parameters**.
   - Physically, `t*_φ` is the cumulative structure energy extracted per unit initial stratification energy, so `A_φ(c4) ≈ 1 / Γ_eff(c4)` is simply the **inverse bulk mixing efficiency**.
   - In the sharp two-layer limit (`h_t → 0`), `φ(0) = ½ g Δρ z_t (H0 − z_t) = ½ g Δρ L_pyc²`, so `τ_φ` automatically contains `L_pyc = sqrt(z_t (H0 − z_t))` while also accounting for finite thermocline thickness `h_t` (and arbitrary density profiles).

2. **Active-phase mixing efficiency `Γ_eff(c4)` is depth-independent to `< 1%` across `H0 = 40–300 m`.**
   Across all 60 runs in `sweeps/depth_c4_scaling`, the linear-phase slope `Γ_mid = −(dφ/dt) / P_str` (evaluated over `φ* ∈ [0.3, 0.8]`) has `CV = 0.17%–1.15%` at every `c4`.

3. **The small residual uptick at shallow depth (`H0 = 40 m`) — and the mild `U0`/`ΔT`/`CD` spread from `dimensional_scaling` — come from the same single dimensionless number:**
   ```
   Π_L = (L_O / L_pyc)² = P_d / (g'^(3/2) · L_pyc^(1/2)),       g' = g Δρ / ρ₀,
   ```
   where `L_O = (P_d / N_L³)^(1/2)` is the Ozmidov length scale based on `N_L² = g' / L_pyc`.
   - When `Π_L` is non-negligible (`~10⁻³`, as in `100×`-scaled `str_a` sweeps at shallow depth, strong currents, or weak stratification), the late-stage tail (`φ* < 0.2 → 0.01`) bends from linear to exponential decay, delaying the `φ* = 0.01` crossing.
   - Across all **234 runs**, `t*_φ / A_φ(c4) ≈ 0.946 · (1 + 63.6 · Π_L)` (`r = +0.945`), cutting overall `CV` from `8.59%` (original `L_pyc + A(c4)`) down to **`2.17%`**.
   - **Practical takeaway for realistic conditions**: for realistic offshore wind `str_a ~ 7.5×10⁻⁵ m⁻¹`, `Π_L ~ 10⁻⁵` (`64 · Π_L < 0.001`, i.e., `< 0.1%`). Thus **no `Π_L` correction is needed in practice** — the simple `t*_φ = t · P_str / φ(0)` scaling with `A_φ(c4)` is already depth-independent.

---

## 1. Why `sweeps/c4_scaling` Showed a Depth Offset

In `sweeps/c4_scaling`, two `(H0, z_t)` pairs were compared at fixed `temp_ht = 10 m`:
- `(H0 = 75 m, z_t = 35 m)`: `z_t/H0 = 0.467`, `h_t/H0 = 0.133`, `φ(0) / (½ g Δρ L_pyc²) = 0.9417`
- `(H0 = 150 m, z_t = 45 m)`: `z_t/H0 = 0.300`, `h_t/H0 = 0.067`, `φ(0) / (½ g Δρ L_pyc²) = 0.9829`

Because `t*_pyc = t · P_str / (g Δρ L_pyc²)` uses the sharp two-layer energy scale `g Δρ L_pyc²` while `φ*(t) = φ(t) / φ(0)` starts from the smaller finite-thickness `φ(0)`, the shallower column starts with `4.4%` less actual PEA relative to `g Δρ L_pyc²` and therefore crosses `φ* = 0.01` `~4.4%` earlier in `t*_pyc`.

| `c4` | `t*_pyc` (`75 m`) | `t*_pyc` (`150 m`) | Ratio `150/75` | `t*_φ` (`75 m`) | `t*_φ` (`150 m`) | Ratio `150/75` |
|---|---|---|---|---|---|---|
| `0.100` | `2.3269` | `2.4187` | `1.0395` | `4.9419` | `4.9216` | `0.9959` |
| `0.250` | `2.3358` | `2.4490` | `1.0484` | `4.9609` | `4.9833` | `1.0045` |
| `0.450` | `2.3532` | `2.4819` | `1.0547` | `4.9977` | `5.0503` | `1.0105` |
| `0.650` | `2.4108` | `2.5431` | `1.0549` | `5.1202` | `5.1749` | `1.0107` |
| `0.800` | `2.5074` | `2.6465` | `1.0555` | `5.3253` | `5.3852` | `1.0113` |
| `0.875` | `2.6170` | `2.7656` | `1.0568` | `5.5582` | `5.6277` | `1.0125` |
| `0.925` | `2.8219` | `2.9427` | `1.0428` | `5.9933` | `5.9879` | `0.9991` |
| `0.950` | `3.0167` | `3.1429` | `1.0418` | `6.4070` | `6.3954` | `0.9982` |
| `0.975` | `3.2751` | `3.4123` | `1.0419` | `6.9557` | `6.9435` | `0.9982` |
| `0.990` | `3.4667` | `3.6104` | `1.0415` | `7.3627` | `7.3466` | `0.9978` |
| `1.000` | `3.5959` | `3.7625` | `1.0463` | `7.6370` | `7.6560` | `1.0025` |
| **Mean** | — | — | **`1.0476`** | — | — | **`1.0037`** |

![c4 scaling comparison: L_pyc vs exact initial PEA](../figures/depth_dep_c4_scaling_comparison.png)

---

## 2. Dedicated Depth Sweep (`H0 = 40–300 m`, 60 runs)

**Template**: `sweeps/depth_c4_scaling/sweep.yaml`
- `H0 ∈ {40, 75, 100, 150, 200, 300} m` × fixed relative pycnocline depth `z_t/H0 ∈ {0.3, 0.5}` (12 pairs)
- × `c4 ∈ {0.25, 0.45, 0.80, 0.95, 0.99}` (`str_a = 7.5e-3`, `CD = 0.63`, `temp_dT = 10 °C`, `temp_ht = 10 m`, `U0 = 0.2 m/s`).

| `c4` | `t*_pyc` (mean ± std, CV) | `t*_φ` (mean ± std, CV) | Linear-phase `Γ_mid` (mean ± std, CV) |
|---|---|---|---|
| `0.25` | `2.3745 ± 0.0997` (`0.0420`) | `5.0120 ± 0.1352` (`0.0270`) | `0.2092 ± 0.0011` (**`0.0054`**) |
| `0.45` | `2.3994 ± 0.1075` (`0.0448`) | `5.0637 ± 0.1227` (`0.0242`) | `0.2065 ± 0.0013` (**`0.0062`**) |
| `0.80` | `2.5435 ± 0.1509` (`0.0593`) | `5.3620 ± 0.0565` (`0.0105`) | `0.1954 ± 0.0022` (**`0.0115`**) |
| `0.95` | `3.0511 ± 0.1186` (`0.0389`) | `6.4417 ± 0.2016` (`0.0313`) | `0.1649 ± 0.0005` (**`0.0030`**) |
| `0.99` | `3.5015 ± 0.1543` (`0.0441`) | `7.3898 ± 0.1894` (`0.0256`) | `0.1424 ± 0.0002` (**`0.0017`**) |

Key observations across the 7.5× depth range:
- Under `t*_pyc`, `H0 = 40 m` drops 13–17% below `H0 = 300 m` because `φ(0) / (½ g Δρ L_pyc²) = 0.817` at `40 m` vs. `0.997` at `300 m`.
- Under `t*_φ`, the curve is **flat to within ~1–2% from `H0 = 75 m` to `300 m`** (e.g., at `c4 = 0.45, z_t/H0 = 0.5`: `4.986, 4.975, 4.976, 4.975, 4.986`), with only a modest +5–7% uptick at the shallowest depth (`H0 = 40 m`).
- Asymmetric pycnoclines (`z_t/H0 = 0.3`) sit ~1.0–1.5% above centered ones (`z_t/H0 = 0.5`), consistent with `L_pyc` being slightly smaller at `z_t/H0 = 0.3` (Section 4).
- During the active linear erosion phase (`φ* ∈ [0.3, 0.8]`), `Γ_mid = −(dφ/dt) / P_str` is **strictly depth-independent** (`CV ≤ 1.15%`, and `0.17%–0.62%` for `c4 ∈ {0.25, 0.45, 0.95, 0.99}`).

![Depth scaling across H0 = 40–300 m](../figures/depth_dep_H0_curves.png)

---

## 3. Confounder Controls: Thermocline Thickness (`h_t`) and Vertical Resolution (`N`)

### Thermocline thickness control (`sweeps/depth_controls/sweep.yaml`, 16 runs)
Testing `temp_ht ∈ {5, 10, 20} m` at `H0 ∈ {40, 75, 150, 300} m` (`z_t/H0 = 0.5`, `c4 ∈ {0.45, 0.95}`):
- Under `t*_pyc`, changing `h_t` from `5 m` to `20 m` at `H0 = 40 m` drops `t*_pyc` by **38%** (`2.484 → 1.545`), giving an overall `CV = 0.1408` across `depth_controls`.
- Under `t*_φ`, the same 4× change in `h_t` shifts `t*_φ` by only `4.9%` at `40 m` and `1.3%–2.4%` at `75–300 m`, reducing `CV` by **3.8×** (`0.1408 → 0.0368`).
- Comparing matched `h_t/H0 = 1/15` (`75 m / 5 m`, `150 m / 10 m`, `300 m / 20 m`) confirms that the remaining mild shallow-depth uptick (`5.085 → 4.976 → 4.935` at `c4 = 0.45`; `6.455 → 6.303 → 6.206` at `c4 = 0.95`) is a genuine (small) physical depth trend, opposite in sign to the geometric `h_t/H0` artifact.

### Vertical resolution control (`sweeps/depth_res_check/sweep.yaml`, 6 runs)
Doubling vertical levels from `N = 40` to `N = 80` at `H0 ∈ {40, 150, 300} m` and `c4 ∈ {0.45, 0.95}` changes `t*_φ` by **`−0.17%` to `+0.03%`** (visually indistinguishable). Numerical resolution plays no role.

![Controls: thermocline thickness and vertical resolution](../figures/depth_dep_controls_ht_res.png)

---

## 4. Physical Mechanism of the Residual Spread: `Π_L = (L_O / L_pyc)²`

Once `φ(0)` removes the geometric `h_t/H0` effect, why does `t*_φ` still increase slightly at shallow `H0` (`40 m`), high `U0`, high `CD`, or low `ΔT`?

From the governing parameters `(P_d, g', L_pyc)` — where `P_d = 0.5 C_D a u³` (`m² s⁻³`) and `g' = g Δρ / ρ₀` (`m s⁻²`) — the unique dimensionless ratio is:
```
Π_L = P_d / (g'^(3/2) · L_pyc^(1/2)) = (L_O / L_pyc)²,
```
where `L_O = (P_d / N_L³)^(1/2)` is the Ozmidov length scale for bulk buoyancy frequency `N_L² = g' / L_pyc`.

- **Early/mid phase (`φ*` from `1.0` down to `~0.2`)**: `L_O(t) ≪ L_pyc`, so turbulence is buoyancy-controlled and erodes stratification at a constant efficiency `Γ_mid(c4)` (`−dφ/dt = Γ_mid · P_str`), independent of `H0` and `Π_L`.
- **Late-stage tail (`φ* < 0.2 → 0.01`)**: as `Δρ(t)` decays, `L_O(t)` grows until it reaches the column/pycnocline scale, causing `φ*(t)` to transition from linear decay to an exponential diffusive tail. Larger initial `Π_L` triggers this transition earlier, stretching the tail and increasing `t*_φ(0.01)` linearly in `Π_L`.

This single ratio unifies **every** remaining trend across all 234 runs:
- Shallower `H0` (smaller `L_pyc`) → larger `Π_L` → slightly larger `t*_φ`
- Asymmetric `z_t/H0 = 0.3` vs `0.5` (slightly smaller `L_pyc`) → slightly larger `Π_L` → slightly larger `t*_φ`
- Higher `U0` or `CD` (larger `P_d`) → larger `Π_L` → larger `t*_φ`
- Lower `ΔT` (smaller `g'`) → larger `Π_L` → larger `t*_φ`
- Realistic `str_a = 7.5×10⁻⁵` vs `100×` scaled `7.5×10⁻³` (100× smaller `P_d`) → `Π_L ~ 10⁻⁵` → straightest `φ*(t)` ramp and lowest `t*_φ` (matching the observation in `notes/mixing_timescale_analysis.md` Section 3).

![Physical mechanism: Pi_L collapse and late-stage tail](../figures/depth_dep_mechanism_PiL.png)

---

## 5. Universal Collapse Across All 234 Runs

Fitting `A_φ(c4) = a0 + a1·c4 + a2·c4² + a3·c4^n` to `sweeps/c4_scaling` gives:
```
a0 = 4.930539,  a1 = -0.005465,  a2 = 0.525001,  a3 = 2.223041,  n = 15.688375
```
(relative RMSE `0.339%`; note `A_φ(c4) ≈ 2 · A(c4) / 0.96 ≈ 1 / Γ_eff(c4)`).

| Dataset | `t*_pyc / A(c4)` (CV) | `t*_φ / A_φ(c4)` (CV) | With `(1 + 63.6 · Π_L)` (CV) |
|---|---|---|---|
| Original 152 runs | `1.0231 ± 0.0888` (`0.0868`) | `1.0256 ± 0.0872` (`0.0850`) | — |
| `depth_c4_scaling` (60 runs, `40–300 m`) | `0.9921 ± 0.0460` (`0.0464`) | `1.0073 ± 0.0250` (`0.0248`) | — |
| `depth_controls` (16 runs, `h_t = 5, 20 m`) | `0.9405 ± 0.1324` (`0.1408`) | `1.0076 ± 0.0371` (`0.0368`) | — |
| **All 234 runs** | `1.0082 ± 0.0866` (`0.0859`) | `1.0192 ± 0.0727` (`0.0714`) | **`1.0000 ± 0.0217` (`0.0217`)** |

![Universal collapse across all 234 runs](../figures/depth_dep_universal_collapse.png)

### Recommendation for keeping the dimensional analysis simple

- **Adopt `τ_φ = φ(0) / P_str` (`t*_φ = t · P_str / φ(0)`)** as the primary dimensionless time. It is *simpler* and *more intuitive* than `g Δρ L_pyc² / P_str` (directly equal to energy required divided by power available, with `A_φ(c4) = 1 / Γ_eff(c4)`), reduces to `½ g Δρ L_pyc² / P_str` for a sharp two-layer profile, and removes the `H0` offset in `A(c4)` and the `h_t` sensitivity with zero extra parameters.
- **Keep `Π_L = (L_O / L_pyc)²` as a regime validity criterion rather than complicating the formula**: for `Π_L ≪ 10⁻³` (which holds by two orders of magnitude for realistic offshore wind `str_a`), `t*_φ,mix ≈ A_φ(c4)` is depth-independent and linear to ~1%. Only when `Π_L ~ 10⁻³–10⁻²` (e.g., `100×`-scaled `str_a` in shallow or weakly stratified water) does the late-stage diffusive tail add a `~64 · Π_L` delay to the `φ* = 0.01` threshold.

---

## 6. Reproduction Commands

```bash
# New sweeps (82 runs total; existing 152 runs linked from lustre or run via mixing_timescale_analysis.md)
python tools/prep_pycnocline_zt_sweep.py sweeps/depth_c4_scaling/sweep.yaml
python tools/run_sweep.py sweeps/depth_c4_scaling/manifest.yaml

python tools/prep_pycnocline_zt_sweep.py sweeps/depth_controls/sweep.yaml
python tools/run_sweep.py sweeps/depth_controls/manifest.yaml

python tools/prep_pycnocline_zt_sweep.py sweeps/depth_res_check/sweep.yaml
python tools/run_sweep.py sweeps/depth_res_check/manifest.yaml

# Run full analysis across all 234 runs and save all 5 figures
python analysis/depth_dependence.py --save
```
