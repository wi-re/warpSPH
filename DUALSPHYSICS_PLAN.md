# DualSPHysics reference scheme

Target the single-phase DualSPHysics 5.4.355 Symplectic implementation, starting with fixed-resolution fluid and prescribed sampled mDBC walls. The user requested independent qualification of each module on 12 December 2026.

1. Register the Warp scheme and qualify density-diffusion mode 1 on actual DualSPHysics fluid and wall contributions.
2. Match the predictor and Padé corrector, then the continuity, pressure, viscosity and mDBC reconstruction stages against per-particle reference values.
3. Check initialization, timestep selection, kernel-specific terms, shifting, optional contact and particle exclusion against the corresponding reference branches. Run the complete trajectory and compare physical benchmarks.

Before all stages are verified, the runner entry is a partial implementation. Keep existing schemes independent and stop after each measured change.

## Qualified scope

Mode-1 diffusion has been checked on fixed-resolution Wendland C2 and cubic
channels with sampled mDBC. In the unshifted symplectic step, the shared
mechanical integrator supplies the predictor, velocity kick and trapezoidal
drift. The [density corrector](src/warpSPH/modules/dualsphysics/symplectic.py)
uses the full midpoint rate. It reproduced the independent 7,200-particle
dam-break impact update to 0.000003 kg/m³ RMS when supplied the same rates.
Mapping fluid positions into the primary periodic cell at the force stages and
at acceptance reduces late near-wall pressure work in the startup channel
from 9.347 to 1.217 µJ/kg, against 0.3855 µJ/kg in DualSPHysics. Particle exclusion
and low-density handling remain open. Next compare the force equations,
starting with the summed pressure in the reference and the negative-pressure
branch the public preset inherits. The channel driver already selects the sum.
[Equations and configuration](docs/CONFIGURATION.md#dualsphysics-reference-scheme)
