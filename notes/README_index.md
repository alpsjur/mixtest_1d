# Index: structure-induced mixing exploration notes

Analyses using the `bodyforce.mode: uniform` / `profile` setup and realistic
`str_a` anchors are indexed below.

- **`mixing_timescale_analysis.md`** — dimensional-scaling analysis of full-depth
  `STRUCTURE_MIXING` timescales under `bodyforce.mode: uniform` using exact
  initial-PEA scaling `t* = t · P_str / φ(0)` (`234` runs total): 2-run realistic
  vs. `100×` scaled `str_a` pilot, 128-run parameter-space sweep, 22-run fine `c4`
  sweep over `[0.10, 1.00]`, 60-run depth sweep (`H0 = 40–300 m`), and 22 control
  runs (`temp_ht` and vertical resolution `N`).
- **`floating_foundation_mixing_analysis.md`** — spar (130 m draft) vs. semisub
  (25 m draft) with realistic Norkyst `str_a`, `H0 = 200 m`, fixed 30-day runs:
  `str_a` scaling pilot (20 runs), uniform-flow sweep over `z_t`, `Δρ`, `U0`
  (108 runs), and surface-intensified shear sweep at matched depth-mean speed
  (126 runs). Reports 15-day erosion, `PEA_50` vs. whole-column PEA, and a
  `z_t/d` collapse. Includes open issues to check.
