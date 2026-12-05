# Index: structure-induced mixing exploration notes

Previous notes from the earlier `bodyforce.BFRC_U` setup have been archived in
`notes/archive/`. New analyses using the current `bodyforce.mode: uniform`
setup and realistic `str_a` anchors are indexed below.

- **`mixing_timescale_analysis.md`** — independent rebuild of the Carpenter et
  al. (2016) dimensional-scaling analysis under `bodyforce.mode: uniform`:
  2-run pilot comparing realistic (`7.5e-5 m⁻¹`) vs. `100×` scaled (`7.5e-3 m⁻¹`)
  1-turbine semisubmersible `str_a`, 128-run unified sweep across `(H0, temp_zt)`,
  `CD`, `temp_dT`, `U0`, and `c4 ∈ {0.45, 0.95}`, and 22-run fine `c4` sweep
  over `[0.10, 1.00]`.
- **`floating_foundation_mixing_analysis.md`** — spar (130 m draft) vs. semisub
  (25 m draft) with realistic Norkyst `str_a`, `H0 = 200 m`, fixed 30-day runs:
  `str_a` scaling pilot (20 runs), uniform-flow sweep over `z_t`, `Δρ`, `U0`
  (108 runs), and surface-intensified shear sweep at matched depth-mean speed
  (126 runs). Reports 15-day erosion, `PEA_50` vs. whole-column PEA, and a
  `z_t/d` collapse. Includes open issues to check.
