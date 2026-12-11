# python
"""
Physical constants shared across utils/ and analysis/.

These must stay in sync with the hardcoded EOS/Boussinesq values in
templates/mixtest_1d.in.j2 (RHO0, R0, TCOEF are not currently exposed as
config parameters there).
"""

G = 9.81          # gravitational acceleration [m s-2]
RHO0 = 1025.0     # Boussinesq reference density [kg m-3] (template RHO0)
R0 = 1027.0       # linear EOS reference density [kg m-3]  (template R0)
TCOEF = 1.7e-4    # thermal expansion coefficient [degC-1] (template TCOEF)
