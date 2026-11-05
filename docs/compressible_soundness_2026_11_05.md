# Compressible numerical soundness continuation

## Completed matrix and matched performance

The selected numerical pair is frontend `8c878ac` / core `ec98cc0`.
Core `f8b0f51` subsequently improves GPU integer sorting with exact CSR and
saved-field equality; see [final CPU/CUDA performance](native_frontend_performance_2026_11_05.md).
Unchanged operator rows retain their earlier qualified source pins; all affected
PESPH rows are rerun on this final pair. Curation records each cell's exact source.
All **142 supported cells across ten methods** reach their original physical
endpoints with finite positive states; eight declared mixed-gas exclusions remain.
The separate NonlocalThermal entropy alternative completes all 13 supported cells.
Full CUDA FP64 Kidder reruns replace the small CPU diagnostic cells in final curation.
This is endpoint qualification, not a claim that every discretization conserves energy.

| Method | Worst closed endpoint energy change | CPU completed interval | CUDA completed interval |
| --- | ---: | ---: | ---: |
| Monaghan | -0.028225% | 2.01× | 1.95× |
| Monaghan-CD | -0.0298136% | 2.02× | 1.98× |
| CompSPH | +2.48182e-05% | 2.67× | 1.78× |
| CRKSPH | -0.000161112% | 2.92× | 2.24× |
| PESPH-E | -8.94976e-06% | 2.45× | 1.81× |
| PESPH-A · SwiftLocal | -9.55268% | not timed | not timed |
| PESPH-A · NonlocalThermal | -0.243453% | 2.48× | 1.87× |
| GSPH | -0.0359222% | 2.11× | 1.88× |
| InutsukaGSPH | -0.0273755% | 2.00× | 1.78× |
| MFM | +0.000168593% | 1.05× | 2.08× |
| MFV | -7.10022e-05% | 0.92× | 2.00× |

Energy uses Float64 products/sums of saved physical fields, comparing endpoint
with initial energy; driven Kidder and reservoir/open systems are excluded.
SwiftLocal remains experimental with a shared 9.55% Sedov energy defect.
The explicit NonlocalThermal alternative reduces this to 0.24345% at original CFL;
its timestep-convergence evidence appears below. Neither policy is silently replaced.

Ratios are Warp/native-selection time for matched, uninstrumented completed
accepted-step intervals: Gresho FP32, CPU 4,096 particles on one pinned thread,
CUDA 65,536 particles with four pinned host threads. Five warmup steps precede
20 timed steps, excluding compilation. All initial primary particle fields,
physical arguments, resolved solver configurations and accepted clocks match.
CSR values appear above; full CSR/1/2/4-chunk evidence includes complete public
operator calls, separate exclusive stage attribution, observed dispatch and GPU
kernel policies. CPU MFM/MFV isolated flux calls are 0.82×/0.70×: a retained
native CPU regression. SPH remains mixed execution; native meshless numerical
kernels still use the Torch/Python controller. No whole-solver C++ claim is made.

Core `416b213` repairs only the benchmark CompSPH vector-field chunk budget.
Fresh corrected chunk measurements supersede retained setup-guard failures;
the numerical source pair and library hashes remain unchanged.


The user authorized this investigation after the clean frontend `890904b` /
core `942c751` checkpoint. The window is 5 November, 00:11–08:11 UTC.
Native implementation qualification remains separate from method improvements.
Historical particle equality is diagnostic, not the acceptance target.

## Qualified increments

- Frontend `c87fd92`: Monaghan's integrated total-energy derivative now includes
  the viscous heating already present in its internal-energy derivative. The
  active-heating regression checks the per-particle derivative identity.
- Paired core `08e3d86`: Warp and native/frontend geometry wrap relative
  displacements without add-half/subtract cancellation. The half-box convention
  is preserved. The frontend CRK close-pair oracle now expects both directional
  gradients; the old arithmetic erased one and halved this pressure force.
  No operator tolerance was relaxed.
- Midpoint reconstruction now forms `(vi-vj) - phi/2*(Ji*xij+Jj*xij)` in
  Warp and a shared native CRK/dissipation helper. Reconstructing two absolute
  velocities separately introduced bulk-frame rounding into the small jump.
  Independent stored-input force/heating oracles fail all six old controls;
  the repaired CPU/CUDA FP32/FP64 families pass their existing tolerances.
  Analytic Warp derivatives and compatible force/work checks also pass.
  Each Jacobian correction is scaled before addition to preserve finite range;
  the initial factored sum overflowed in five retained extreme-range controls.
- Godunov and Inutsuka pair reconstruction and Riemann solves now use the
  queried particle's sampled rest frame. Thermal work retains the small relative
  star velocity rather than subtracting bulk velocities afterwards. All twelve
  old uniform-boost controls fail; the repaired six solvers, both orders and
  shared native/Warp implementations pass CPU/CUDA FP32/FP64 controls, existing
  conservation checks and Warp finite-difference derivatives. The optional
  time-centred energy velocity is represented as its acceleration increment.
- Inutsuka Gaussian volume moments use an orthogonal Hermite expansion:
  `E[V²] = a0² + a1² + 2 a2² + 6 a3²`. This is the same polynomial
  interpolation and Gaussian integral, with a nonnegative sum of squares and
  dimensionless coefficients. It removes avoidable `s^-3`/`h^6` range loss.
  Force and work apply mass and displacement/support ratios before forming a
  second inverse length. Independent quadrature, extreme length-unit controls,
  full CPU/CUDA FP32/FP64 pair families and Warp derivative checks pass.
  Cubic interpolation is explicitly enabled in the native regression suite;
  its bare parameter struct otherwise selects the linear fallback.
- New GSPH configurations use the existing `shockSwitchC=3` strong-compression
  fallback. Its complete supported row (13 cases, two mixed-gas exclusions)
  reaches finite positive endpoints, fixing the default cold-Noh/Sedov negative
  thermal states. Smooth pairs retain harmonic second-order reconstruction;
  saved and explicit zero-switch configurations retain their original policy.
- Inutsuka force/work skip a zero-separation pair before evaluating its
  undefined interpolation axis. Distinct FP32 particles were exactly coincident
  in the last regular state before the linear-volume KH failure. Their Gaussian
  gradient is zero, while density sums must still include both particles.
  The original linear/cubic controls both produce NaNs; the corrected full
  CPU/CUDA FP32/FP64 Godunov/moment families pass. Complete KH/row qualification
  is retained separately from this direct finite-origin regression.

On identical stored FP32 Sod inputs and CSR, the independent long-double
pressure-force oracle gives mean errors **0.0127883 → 0.0000394020** for Warp
on the same CPU. Native CPU is **0.0000369455** with either version on this state.
Tests additionally cover the half-box predecessor, translated images, tiny
separations and piecewise derivatives in FP32/FP64 on CPU/CUDA. HIP runtime is
not qualified by these NVIDIA runs.

## Monaghan: shared cold-Noh failure

The original full-resolution row completes 14 admissible cases, including
274,625-particle 3D Sedov. Periodic Noh reaches its endpoint with negative
internal energy. Fresh all-Warp reproduces its first violation at
`t=0.000121` and final statistics to roundoff: this is a shared method issue.
The expanding periodic seam develops negative conjugate viscous heating when
the default `Limited` reconstruction reverses the sampled normal velocity jump.

The existing opt-in `MonotoneLimited` normal-jump bound completes full Noh on
CPU Warp, CUDA Warp and CUDA native, with matching statistics:

| Noh quantity | Default Limited | MonotoneLimited |
| --- | ---: | ---: |
| Minimum specific internal energy | -2.5850e-5 | +7.2357e-9 |
| Post-shock density error | 0.0644094% | 0.0642521% |
| Relative physical-energy change | +0.0043787% | +0.0043855% |

This uses no thermal floor or conservation correction. The complete explicit
policy row finishes all 15 cases. Matched-geometry controls put its additional
Gresho velocity L1 error at 0.00358 (peak speed 1), hydrostatic maximum-pressure
error at 0.00169 (pressure 1), and wave velocity L1 error at 7.66e-7.
New Monaghan/PESPH configurations therefore use this bounded reconstruction;
explicit and saved `Limited` configurations retain the original method.
This favors admissibility and conjugate dissipative work, not uniformly lower
analytical error. The full final-source matrix remains a separate qualification.

## Evidence and scope

The meshless reservoir wrapper now exposes its physical adjacency contract
(`None`), keeping exterior quadrature rows in `full.adjacency`. This fixes the
AttributeError introduced by row-layout checks in stage preparation, RHS return
and finalization. Existing completed open-Noh and chunk lifecycle tests pass
CPU Warp/native and CUDA native. Evaluation excludes reservoir-fed meshless Noh
from closed-particle-energy drift; the finite SPH cloud retains its closed budget.

The meshless core's retry chain previously replaced a physical vacuum-opening
pair by a zero velocity jump and nonzero pressure. The corrected shared core
samples exact vacuum/rarefaction fans and accepts their zero star pressure.
The material-aware frontend Warp path reuses the core helpers. Full original
MFV Noh changes from minimum `u=-9.5938e-8` to `u=+9.9980e-9` on CPU and CUDA,
with Warp/native total-energy changes at roundoff. MFM remains positive.
Independent fan/exterior-state fluxes, core Torch derivatives, native graph
execution, material/chunk conservation and core owner suites pass. No floors,
timesteps or tolerances were changed for this correction.

`PESPH entropyHeating=NonlocalThermal` is a separate, explicit experimental
alternative to the matrix's historical `SwiftLocal` entropy conversion. With
`G=dU/dA`, it conducts `theta=A*G/m` using symmetric positive Price2008 pairs
and allocates specific heating as `dA=m*q/G`. Thus the continuous thermal
power is `G·dA=sum(m*q)`; each conduction pair produces nonnegative entropy
`sum(m*log(A)/(gamma-1))`. Viscosity uses Raw or MonotoneLimited pair work.
The existing Guarded default, SwiftLocal and conductivity-free NonlocalPower
contracts remain explicit. Independent dense energy gradients, active heat
transport, adaptive total-power/entropy and restart checks pass CPU and CUDA;
trajectory qualification is recorded separately. This adds one bounded
transpose-neighbour pass and reuses existing Warp/native operators.
The separate ThermalEnergy IC contraction requires `1 < gamma < 2`;
Kidder's `gamma=3` uses PressureVolume initialization. The new heat allocation
itself passes independent dense energy/entropy controls at `gamma=3` too.

CRK has the same reconstruction reversal in periodic cold Noh, while compatible
work conserves total energy to roundoff. New CRK configurations now bound the
reconstructed normal jump between zero and its sampled value. The shared native
pair implements the bound for both acceleration and compatible work; Warp's
standalone thermal derivative applies it too. Saved configurations without the
new flag preserve their original policy.

Full-resolution FP64 Noh controls, with unchanged endpoints and guards:

| CRK policy | Minimum specific internal energy | Relative energy change |
| --- | ---: | ---: |
| Original reconstruction, CPU Warp | -2.36605e-4 | +3.22e-14 |
| Bounded reconstruction, CPU Warp | +5.15194e-9 | -4.26e-14 |
| Bounded reconstruction, CPU native | +5.15194e-9 | -4.29e-14 |
| Bounded reconstruction, CUDA Warp | +5.15194e-9 | -4.29e-14 |
| Bounded reconstruction, CUDA native | +5.15194e-9 | -4.24e-14 |

Independent expanding/compressing pair controls verify removal of negative
viscous heating without disabling compressive heating. Full native CRK families
pass on CPU and CUDA FP32/FP64, including CUDA stream/graph replay. Existing
Warp force and thermal finite-difference derivative checks pass. This is a
method robustness change, not evidence that historical trajectories are exact.

Raw states, per-step histories, source archives, library hashes, failure receipts
and figures: external `core/experiments/compressible-soundness-20261105/`.
Reproduction sources: external research repository,
`experiments/frontend-operators/compressible-soundness-20261105/`.
Every matrix case starts from fresh seeded initial conditions. Failed states
never feed another case. These diagnostic calls are numerical qualification;
their recorded wall times are not matched, uninstrumented performance evidence.

The repaired Inutsuka linear-volume row now reaches every supported endpoint,
including both 65,536-particle Kelvin–Helmholtz cases and 3D Sedov. New factories
select this linear interpolant; explicit/saved cubic interpolation remains
available through `diffusionParams.cubicVolume`. The configuration round-trip
and existing Godunov CPU tests pass with this deliberate default change.

## Final-source controls and remaining accuracy work

The final paired GPU source inventory passes all 62 HIP gfx942 translation-unit
compilations. This is compile-only coverage: AMD execution, ROCm-Torch host
linkage and packaged-wheel qualification remain untested. CPU FP64 continuation,
compatible-work and entropy checks pass 62 cases; two reference-only
differentiable-force controls pass separately on Warp. Both explicit nonlocal
entropy policies retain active state and source policy through CPU/CUDA restart.
Native primal-only declarations remain explicit.

The original nx256 Sedov entropy alternative converges under timestep refinement:

| CFL | Relative physical-energy change | Volume-weighted density L1 |
| --- | ---: | ---: |
| 0.15 | -0.243420% | 0.118124 |
| 0.075 | -0.0747803% | 0.112508 |
| 0.0375 | -0.0223578% | 0.106478 |

Every run uses the prescribed-energy IC and reaches the same physical endpoint;
there is no floor or post-step energy correction. Continuous energy and entropy
oracles pass independently; the remaining finite-step error is not an exact-match
backend acceptance gate. SwiftLocal's larger shared energy defect remains an
explicit experimental limitation.

Fresh same-formulation CRK Gresho controls have identical primary IC hashes and
zero native calls in the all-Warp dispatch trace. Native versus fresh Warp differs
by 0.503% in the tangential-velocity *error metric*, 0.00425% in retained kinetic
energy, and 0.01994% in maximum speed. The historical error-metric change is about
47%; it mainly measures the changed formulation, not native-only field error.
Near-zero momentum changes are assessed absolutely, not by unstable percentages.

PESPH now avoids two unnecessary dynamic-range losses in both implementations:
`P/y²` is evaluated as `1/y` for energy or `y^(gamma-2)` for entropy, and each
pair weight is scaled by its pressure factor and inverse query mass before
multiplying the second weight. The old code fails all 16 physical thermal/mass
unit-covariance controls despite representable inputs and expected forces,
including NaNs and a roughly 18% low-scale entropy-force error. The repaired
controls pass CPU/CUDA FP32/FP64, together with the existing independent pressure,
conservation, Warp derivative, entropy-power and native restart checks. No
thermal floor, tolerance or physical discretization was changed. All three affected
matrix rows and their CUDA FP64 Kidder controls completed on the separate frozen
increment before final timing.

The same-formulation pressure-energy wave remains precision-sensitive: Current FP32
native/Warp normalized velocity L1 errors are 0.0120312 / 0.0109449, a difference
of 0.00108636 of imposed amplitude (0.1086%). The earlier arithmetic gave
0.0135565 / 0.0110924; that superseded comparison is retained. FP64 controls instead give
0.00518743791270 / 0.00518743791350. This is evidence of precision sensitivity,
not by itself an attribution of the complete FP32 error to one operator.

On the identical current FP32 wave state and real CSR, a separate long-double
force oracle shows the range repair reduces full-chain RMS force error on both
backends: CPU Warp/native improve by 5.34%/6.69%, CUDA by 3.73%/11.42%.
This one-state result does not attribute the complete trajectory difference.
