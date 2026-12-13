# DualSPHysics reference scheme

Target the single-phase DualSPHysics 5.4.355 Symplectic implementation, starting with fixed-resolution fluid and prescribed sampled mDBC walls. The user requested independent qualification of each module on 12 December 2026.

## Equation audit and repair order

1. Record the differences already established. The named default inherits the negative-pressure Antuono branch. The moving tank selects stock's pressure sum in the driver. Artificial viscosity still differs in its distance regularization and density weighting. The two wall density extensions, fit selection, wall continuity and stage timing differ. The tank drivers prescribe different motion quantities. Stock uses adaptive steps and excludes out-of-range particles. The reference and Core kernel coefficients differ. Field precision, expression ordering and time accumulation also differ.
2. Trace the public entry point through release, both stages, finalization, restart and output. Compare both point kernels, every fluid and wall term, all configured slip, shift, viscosity and density-diffusion options, particle selection, and inactive or unavailable extensions. Record the actual dispatch, units and algebra. Mark unsupported and unverified paths explicitly.
3. Audit registered scenes, case data, drivers and temporary source patches. Flag each solver override for deletion from the reference path once the corresponding scheme behavior exists. Preserve measured geometry, material parameters, laboratory excitation and diagnostic replays with their proper provenance.
4. Independently check the audit against the source before making fixes. Classify rounding, equation differences and other differences (inputs, scheduling, capabilities or observations). Keep matching equations alongside the mismatches. An untested equivalence remains open.
5. Start with the smallest verified mismatch with a resolved physical signal, then address viscosity coefficients individually, kernel-specific pressure terms, sampled wall reconstruction and staging, integration/step selection, and optional operators. Set the order from the findings. For each repair require the public scheme path, a reference comparison that failed before the change, and a check on the scene overrides that could hide it. Keep one model change per commit and stop for review after the first fix.
6. Repeat the stock benchmark suite from release after the relevant equations and inputs match. Report containment, particle exclusions, pressure and the published observable separately for each case.

## Current review point

The pre-repair inventory (fluid, walls, integration and scene overrides) is in the companion curvatureBoundaries repository, `docs/dualsphysics-equation-audit.md`. Commit `2ca55674` selects the stock Tait EOS by default. On the 7,200 stock dam-break impact densities its pressure error dropped from 85.97 to 0.0354 Pa RMS. The moving-tank benchmark already forced Tait. The next individual repair is the negative-pressure bulk branch in the default pressure force. The scene audit lists the drivers that currently override that branch.

## Failed physical benchmark

On the 4 mm SPHERIC Test Case 10 moving tank, the preset loses fluid.
The deepest sampled crossing over 7.2 s is 26.43 m in the preset,
12.715 mm in base deltaSPH and 1.525 mm in native DualSPHysics.
The two warpSPH runs have identical initial particle hashes and tank
angles at every saved time. Following the prescribed roll and reproducing
local pressure peaks are insufficient to qualify the fluid trajectory.
The term responsible for the containment regression is unresolved.

## Qualified scope

Sampled-wall ghost placement uses the configured lattice spacing across schemes. In the 5 mm Lobovský dam break, particle artificial viscosity now uses half the support radius. Its impact-stage acceleration error fell from 27.68% to 3.97%. The pressure impulse moved farther from stock. Wall reconstruction, viscosity density weighting and regularization, and timestep selection still differ.

Mode-1 diffusion has been checked on fixed-resolution Wendland C2 and cubic
channels with sampled mDBC. In the unshifted symplectic step, the shared
mechanical integrator supplies the predictor, velocity kick and trapezoidal
drift. The [density corrector](src/warpSPH/modules/dualsphysics/symplectic.py)
uses the full midpoint rate. It reproduced the independent 7,200-particle
dam-break impact update to 0.000003 kg/m³ RMS when supplied the same rates.
With each solver computing its own forces, the startup channel still has
9.347 versus 0.3855 µJ/kg of late near-wall pressure work. Particle exclusion
and low-density handling remain open. Next compare the force equations,
starting with the summed pressure in the reference and the negative-pressure
branch the public preset inherits. The channel driver already selects the sum.
[Equations and configuration](docs/CONFIGURATION.md#dualsphysics-reference-scheme)
