# DualSPHysics reference scheme

Target the single-phase DualSPHysics 5.4.355 Symplectic implementation, starting with fixed-resolution fluid and prescribed sampled mDBC walls. The user requested independent qualification of each module on 12 December 2026.

## Equation audit and repair order

1. Record the differences already established. The original named default inherited the negative-pressure Antuono branch. At that revision the moving-tank driver selected the stock pressure sum. At the audited revision, artificial viscosity differed in its distance regularization and density weighting. The two wall density extensions, fit selection, wall continuity and stage timing differ. The tank drivers prescribe different motion quantities. Stock uses adaptive steps and excludes out-of-range particles. The reference and Core kernel coefficients differ. Field precision, expression ordering and time accumulation also differ.
2. Trace the public entry point through release, both stages, finalization, restart and output. Compare both point kernels, every fluid and wall term, all configured slip, shift, viscosity and density-diffusion options, particle selection, and inactive or unavailable extensions. Record the actual dispatch, units and algebra. Mark unsupported and unverified paths explicitly.
3. Audit registered scenes, case data, drivers and temporary source patches. Flag each solver override for deletion from the reference path once the corresponding scheme behavior exists. Preserve measured geometry, material parameters, laboratory excitation and diagnostic replays with their proper provenance.
4. Independently check the audit against the source before making fixes. Classify rounding, equation differences and other differences (inputs, scheduling, capabilities or observations). Keep matching equations alongside the mismatches. Trace each equivalence through the actual configuration, stage calls and operator branches.
5. Accept a repair when the normal implementation evaluates the specified discrete equation throughout its supported domain. Trace the inputs, coefficients, signs, branches and integration stage through the actual caller. Benchmarks measure the consequences of the implementation. Keep one model change per commit.
6. Repeat the stock benchmark suite from release after the relevant equations and inputs match. Report containment, particle exclusions, pressure and the published observable separately for each case.

## Current review point

On 19 December 2026 the user requested a fix for warpSPH's zero derivatives
in DDT1, DDT2 and DDT2Full. In `2c947fa4`, contributing pairs now reach the
Warp loop adjoint. Position, support, mass and density derivatives agree with
finite differences on CPU and CUDA. The forward equations are unchanged.
Six of 3,264 sampled rates differed by one rounding increment, all in CUDA
DDT1 with original mDBC. See the [gradient and timing checks](reports/ddt-ad-20261219/README.md).

The inventory and measurements are in the companion curvatureBoundaries repository, `docs/dualsphysics-equation-audit.md`. The registered scheme now supplies the Tait EOS, summed pressure with the cubic tensile term, stock artificial and laminar viscosity and their wall coefficient, original mDBC predictor reconstruction, and the DBC/original-mDBC symplectic wall-density update. Density-diffusion modes 0–3 have their discrete pair equations and wall rules. For each particle, the named scheme applies the stock CPU write condition separately to the fluid and boundary sweeps. Stock GPU tests the two sweeps together. The companion comparison drivers read these choices from the DualSPHysics case input. See the [equations and configuration](docs/CONFIGURATION.md#dualsphysics-reference-scheme).

For both mDBC2 slip modes, continuity reads the material wall velocity. For viscosity the wet no-slip wall reflects the ghost velocity about wall motion before taking the tangential projection. On 188 rotating Taylor–Couette rows at 0.1008 s, the RMS viscous velocity discrepancy fell from 8.07e-5 to 8.82e-9 m/s on identical particle states. The companion benchmark results are under `results/free-slip-velocity/`. Remaining mDBC2 differences include sparse density reconstructions, effective mass on inactive rows and the accepted wall state. Then resolve moving-wall kinematics and stock timestep selection, including predictor/corrector viscous-rate maxima. Sampled-wall contact now uses the configured spacing for both distance cutoffs. The velocity ramp, component averaging and evaluation stage still differ. Low-density exclusion, enabled stock shifting/contact, time-dependent viscosity/diffusion, SPS and advanced transport/cleaning remain open. Stock's tabulated Wendland coefficients and Core's coefficients differ. Precision and summation-order differences are recorded separately in the source audit.

## Moving-tank containment failure

Fluid particle centres crossed the physical wall in both 4 mm SPHERIC Test Case 10 runs at `c0ed9b48`. The first observed crossings occurred at 2.966 s in FP32 and 2.682 s in FP64. The maximum penetration fell from 26.43 m to 2.606 mm in FP32 and from 12.563 mm to 2.318 mm in FP64. At 7.2 s, one FP64 particle remained 0.996 mm beyond the right wall. On the 361 native output times the depths were 2.528 mm in FP32, 2.318 mm in FP64 and 1.525 mm in native DualSPHysics. All three runs failed to contain every fluid centre throughout the roll. The cause remains open. See the companion curvatureBoundaries report `docs/warpsph-sloshing-rest-comparison.md`, “Moving-tank containment failed in FP32 and FP64.”

The base delta-SPH comparison uses the position drift velocity for midpoint continuity, material velocity in free-slip wall continuity, and half the compact support radius for artificial viscosity. The scheme equations are in [the configuration guide](docs/CONFIGURATION.md#base-delta-sph-midpoint-and-sampled-walls). The companion measurements are under `results/base-delta-align/`. The viscosity review verified the published density weight and found a pair-force imbalance from the base mean-density denominator. The bounded Taylor–Green release also has a separate wall-diffusion measurement against its analytical initial density.

## Measured scope

* At the recorded Lobovský dam-break impact stage the fluid–fluid artificial-viscosity RMS acceleration error fell from 0.0521924 to 0.00000283 m/s² over 7,200 particles on matched inputs. Stock RMS was 0.690766 m/s².
* The cubic Poiseuille stage had transverse pressure acceleration of 0.0124344 m/s² RMS. The FP64 difference fell from 0.00170053 to 0.0000000111 m/s² with the tensile term.
* On the 4 mm SPHERIC fixed-wall control at 0.010 s, original mDBC reduced the FP64 wall-density RMS difference from 0.00962205 to 0.000265655 kg/m³. On the English DBC wedge at step 25, retaining the accepted density reduced its wall RMS difference from 1.46482 to 0.00008237 kg/m³. The fixed-wall results establish neither moving-wall containment nor full-trajectory agreement.
* On the dam-break release, the FP32 mode-1 DBC predictor and corrector agreed with stock CPU on every zero diffusion rate over 7,200 particles. The predictor RMS difference fell from 1.18966 to 0.000137525 kg/m³/s. In FP64 with the same stored support radius, 33 corrector rows switch because the relative distances round onto the inclusive support boundary in stock.
* The shared unshifted fluid predictor, velocity kick, trapezoidal drift and rational density corrector have been checked on matched rates. The startup-channel pressure-work comparison predates the repairs. The rolling tank has been rerun from release. The remaining full benchmark comparisons are step 6.
