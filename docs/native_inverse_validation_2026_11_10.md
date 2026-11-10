# Native inverse simulations: practical checkpoint, 10 November 2026

Latest gamma comparison: [200-update JVP versus backprop, cost and precision](native_gamma_jvp_comparison_2026_11_10.md).

This follow-up uses the actual CompSPH RHS and package RK2, not a substitute
particle model. The completed native port and original evidence remain sealed.
The reference is the [diffSPH paper](https://arxiv.org/html/2507.21684v1) and its
local inverse-simulation demo; these are new native experiments, not a claim to
reproduce every published setting or result.

## Supported experiments

A periodic mirrored 1D Sod problem uses B7, prescribed acoustic step
`dt=.12*(2/N)/2`, NoScheme supports, real native CSR rebuilding/reuse, and
expanded pair storage for both derivatives and controls. Initial specific
internal energy stays fixed when gamma varies. Topology, limiter/contact/floor
selection and the timestep policy are discrete; continuous positions, mass,
geometry and EOS dependencies remain live. All experiments differentiate the
finite explicit trajectory, not a converged-root solve.

At N=1600 the separate synthetic recovery tasks give:

| Task | Steps / optimizer updates | Initial loss | Best loss | Held-out loss at 2x horizon |
|---|---:|---:|---:|---:|
| Gamma, CPU FP32 | 50 /70 | .131609 | 3.03736e-6 |4.25965e-6 |
| Gamma, CUDA FP32 |400 /70 | .247631 |4.31325e-8 |7.96099e-8 |
| Positive mass basis, CUDA FP32 |50 /40 |5.04130e-5 |2.86727e-6 |3.08986e-6 |
| Tracked-position basis, CUDA FP32 |50 /60 |.00485614 |2.89645e-6 |4.63224e-7 |

Gamma starts at 1.95 and recovers 1.66659093 in the 400-step task (truth 5/3).
The mass/position tasks use 16 fixed smooth basis coefficients, with truth
[.3,-.2,.1,.15,0,...]. Positive masses are renormalized to the same total mass;
initial displacements are bounded by.15dx without crossings. Coefficient error
falls from .40648 to .04084 for mass and .01118 for tracked position. These are
separate identifiable tests, not joint unconstrained per-particle recovery.
Velocity/density-only position observations did not identify the initial
positions reliably; that failed attempt is retained, not counted as success.
The successful position task explicitly includes terminal particle tracking.

At exact rest, compression-only viscosity has a kink. Its selected derivative
is the declared compression-side slope, twice the symmetric difference. A
focused native force regression proves this without pressure subtraction.
Smooth ordinary-regime FP64 trajectory checks converge independently (N1600,
H16 CPU relative errors1.26e-6 positions/1.38e-7 masses/1.92e-7 gamma).
No viscosity convention or tolerance was changed to match a central kink average.

The longer400-step gamma derivative independently matches an FP64 difference to
2.89e-8 relative error. Smooth N1600/H50 position/mass/gamma differences converge
at4.82e-6/2.10e-6/1.80e-6. Recorded trajectories retain positive mass, density and
specific internal energy, zero mass drift, energy drift at most6.65e-7 and
absolute momentum drift2.26e-7. Cyclic particle spacing, measured in the initial
spatial order, stays positive (minimum1.40e-4); raw array order is block ordered
and cannot be used as a crossing test. The incorrect first gap-analysis control
is retained beside the corrected analysis.

## Necessary implementation repairs

Core commit `2054c77` accepts forward dual geometry at native radius/Verlet boundaries,
then strips tangents locally for discrete membership/control snapshots.
`no_grad()` alone does not disable forward AD. Live continuous input geometry
still reaches the SPH operators. A maintained regression covers build, reuse,
filtering, alias identity and downstream density tangents in FP32/FP64.

Rigid-body transforms now stack live tensor scalars instead of constructing a
new `torch.tensor` from their values. Prescribed pose integration assigns new
tensors rather than mutating saved history or leaf inputs. Independent world
coordinate equations, weighted products and differences pass for scalar and
one-element orientation in both precisions on CPU/CUDA. Each old implementation
fails its isolated regression control. Ten-step primal transform sequences are
bitwise identical to the old code for both shapes/precisions. The body object
still receives its updated fields; saved tensor fields retain their old values.
Changed-input CUDA graphs replay forward, VJP and classic JVP pose products in
both precisions under source import/launch guards and the no-Warp installation.
This graph claim covers the pose path, not an arbitrary dynamic-CSR trajectory.

The trajectory/contact regression and Core Verlet suite pass distinct source
import-free and launch-free gates on CPU/CUDA FP32/FP64 (2+6 tests per selection).
Pose regressions add 4 tests per device under each source gate. Fresh normal
installation without Warp passes 52 tests with 4 expected CPU-only CUDA-graph
skips across the four device/precision selections (12 passes per CPU row,
14 per CUDA row). All
970 frontend and 526 Core tracked package files match installed bytes. The new
repairs are Python-only: verified existing native libraries were reused; no
new compiled arithmetic or fresh C++ build is claimed. Failed install attempts
missing build-tool overlays/ninja are retained beside the successful r4 install.

## Practical cost

Warmed medians of two timed repeats after one warmup, one Torch/BLAS CPU thread,
FP32, identical CPU-rounded initial tensors. Wall times exclude media and viewer
registration. These are actual search + trajectory + products; fixed step counts
at different N cover different physical durations, not resolution convergence.

| Device | N | Steps | Primal (s) | Grad forward (s) | Backward (s) | JVP (s) |
|---|---:|---:|---:|---:|---:|---:|
| CPU |1600 |64 |.323 |.368 |3.113 |2.064 |
| CPU |6400 |64 |1.032 |1.106 |12.339 |7.280 |
| CUDA |1600 |64 |.165 |.215 |.234 |.496 |
| CUDA |6400 |64 |.168 |.218 |.242 |.502 |
| CUDA |12800 |64 |.166 |.222 |.254 |.505 |

The 16-step ladder has the same trend. Peak additional Torch allocation for the
12800/64 VJP is428106240 bytes; CPU process peak RSS is a separate cumulative
metric, not an equivalent allocation measurement. No checkpointing is used.
FP32 weighted-product relative differences stay below2.4e-5 across this ladder;
independent FP64 checks carry the derivative accuracy claim. No tolerances were
widened. A peer CUDA process (~5GB, low observed utilization) remained present;
these are occupied-device measurements, not an idle-device hardware certificate.
CUDA time stays flat over this range, indicating substantial launch overhead.
This result does not generalize to IISPH or to every boundary owner.

## Dam-break: derivative and memory qualification, physical blocker

The actual deltaSPH/mDBC path uses a sampled radius .12 circle resting on the floor,
with a live rigid translation and no resampling of its rest particle/ghost
stencil. The fluid IC stays identical. This is a derivative of that discretized
public kinematic path, not a continuum shape derivative or an independently
qualified moving-contact wall model. Topology, surface/contact/fallback choices,
search decisions and ghost construction are selected discrete controls;
continuous positions, density, volumes, pose and body velocities stay live.
The EOS is the case's isothermal closure; no numerical defaults were changed.

At 400 fluid particles/200steps, the placement VJP matches an independent fine
FP64 central difference to1.36e-8 relative error; the weighted placement/motion
VJP/JVP agrees to1.34e-15. Coarser perturbations crossed branches and failed;
the complete perturbation ladder and branch traces are retained.

At 900 fluid particles (5782 total) and800steps, direct unrolling exhausts a95GB
GPU during backward (failed process84.28GiB total;58.60GiB Torch allocated plus
reserved buffers). Temporal chunks of 20 steps reduce **additional peak Torch
allocation to 2.814 GB**, with 8.63 s forward/77.15 s backward. These memory metrics
have different definitions; no unsupported precise memory ratio is claimed.
Checkpoint replay preserves all 17 accepted tensor fields bitwise. The discrete
Verlet state must cross chunk boundaries too: rebuilding it changed summation
order slightly. Checkpointed FP64 products match direct unrolling and streaming
JVP to roundoff; the long FP32 dot discrepancy is1.06e-5 relative. JVP streams
directly; it does not differentiate PyTorch's reentrant checkpoint function.
Snapshots are control data, not detached physical geometry.

A bounded gradient search improves normalized modeled viscous production from
.01514468 at x=-.32 to.01648078 at x=-.3125 (+8.82%). It then stalls under
backtracking. A seemingly better trial x=-.311250001 briefly reaches
rho_min=.490542 at t=.261496, then recovers before coarse progress samples.
Every-step guards reject this trial; it is not a successful design. An
independent five-point grid finds larger modeled values, so no global optimum
is claimed even for this functional.

The physical maximum-dissipation task is **blocked by an unqualified primal
energy/stability regime**, not by a demonstrated pullback error:

| Control at t=.269237 | Fluid count | Viscous production | Unclosed mechanical–viscous–density-diffusion residual / initial energy |
|---|---:|---:|---:|
| Original placement |900 |.009286 |−9.36% |
| Half timestep |900 |.010138 |−9.02% |
| Finer spacing |2025 |.009932 |−5.76% |
| No obstacle, same fluid IC |900 |.002141 |−1.58% |

These rows precede additional contact-energy bookkeeping; they already fail
closure. The refined row also has a small obstacle penetration(.000368).
The source of the residual is not fully isolated. Boundary pressure/continuity,
free-surface pressure switching, discrete contact and stencil construction are
numerical-model dependencies to investigate before physical optimization.
Do not optimize these defects, relax guards or promote a wall-model default.

## Moving-wall work feasibility

After the fixed-placement experiments, an isolated constant-horizontal-velocity
observer attributes pressure/viscous pair forces and no-penetration impulses to
the obstacle. Actuator work is the obstacle velocity dotted with its reaction
on the fluid, including contact impulse work. The viscous objective uses wall
viscous work minus fluid viscous kinetic power; it does not count actuator
extraction as dissipation. Constant body kinetic energy cancels over this window;
startup actuation is outside it. General acceleration, torque, free-body dynamics
and an optimized motion schedule are not qualified here.

At U=.03, short CPU/CUDA FP64 differences validate placement and velocity
partials of both relative viscous production and actuator work (best relative
errors below8e-9), with weighted dots at roundoff. Developed FP32 force partitions
match full production force calls bitwise; adding disjoint parts incurs at most
about1.2e-7 relative roundoff. Active contact numerator/count attribution also
matches. Short real boundary trajectories/products pass distinct source import-
free/launch-free and normal no-Warp installed gates on CPU FP64 and CUDA FP32.
These complement the four-way public API matrix; they are not full installed
800-step campaigns.

At the retained x=-.3125, recorded fixed/moving controls give:

| Quantity | Fixed | U=.03 |
|---|---:|---:|
| Actuator work |0 |−.006349 |
| Fluid mechanical-energy loss |.003498 |.016399 |
| Relative viscous production |.010105 |.010121 |
| Contact dissipation |.011148 |.004296 |
| Remaining energy-budget defect |−.073066 |−.061213 |

The moving trial extracts energy through the actuator. Its lower fluid energy
therefore cannot be scored as pure dissipation. Including this work and contact
bookkeeping still leaves a large residual. Full physical fixed-placement and
motion optimization remain unqualified; no solver-in-the-loop learning claim is
made. The next dependency is a separate numerical wall/pressure-energy and
stability qualification with timestep/resolution controls. The AD repairs and
constrained CompSPH inverse tasks are independently qualified.

All representative runs have Vispy videos and viewer registration;23 videos
were fully decoded and checked against recorded frame counts, with sampled
frames inspected. Superseded layouts, failed installs, OOM and invalid trials
remain evidence. Retained sources/evidence are outside the maintained checkouts.
No merge or push. The plan and fresh-session handoff record the final receipt.

## Retained receipt and reproduction

Maintained code/tests: frontend `3f487ab2`, Core `2054c77`; independent research
sources: `55cb1a769bb0bcf2c3e930377f2282eb6712d596`, branch
`codex/native-inverse-validation-20261110`. The research README names the final
scientific drivers, exact source hashes and superseded controls. It also retains
the offline normal-wheel installer and one-use evidence-copy verifier.

Under `$WARPSPH_DEVELOPMENT_ROOT` (here `/home/lu26029/dev/warpSPHDevelopment`):

```text
core/experiments/native-inverse-validation-20261110/qualification-r1/
```

The receipt contains **7447 files / 682926175 bytes**. Its manifest SHA-256 is
`daa4cd01fe09acd94921790db99242b7d3dd4b6b03c568d3bcbe5ae7d21228ee`.
Every retained file was independently rehashed after copying. Existing sealed
native-library copies are referenced by matching SHA-256, without modifying
those archives or rerunning their finalizers. No source files were removed.

`runs/native-inverse-summary-figures-r2/` contains the inspected PNG/PDF summary;
`runs/native-inverse-media-audit-r1/` contains decoded frame audits. The recorded
research scenes support viewer inspection; restart from the stock case preset
was not qualified. Ordinary imports/tests/builds remain independent of this
external evidence/research workspace. No scientific run remains active.
