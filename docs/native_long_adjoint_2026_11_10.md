# Long-horizon many-control adjoint qualification — 10 November 2026

The long run fits and replays exactly, but its independent gradient checks fail.
The optimizer was correctly blocked before its first update. Small/pilot
derivatives remain qualified; long sensitivity diagnostics are active.

This follows the user's request for a substantially larger, longer useful task. It
is separate from the completed native port and from I7/I8's bounded wall cases.
Work remains in the existing isolated codex worktrees. Core2054c77, frontend
packageb7664d42 and boundaries5ac7bf1 are unchanged; no merge/push. The external
research repository contains the experiment sources, not the maintained packages.

## Task and derivative

A periodic ideal-gas decay flow has 144 independent Fourier phase controls. The
half-plane wavevectors are kx=1..8,ky=-8..8 plus kx=0,ky=1..8. Each mode has fixed
amplitude proportional to |k|^-2 and velocity perpendicular to k. Mass-weighted
mean velocity is removed and initial kinetic energy is normalized to .125 per
unit mass. Thus the design changes vortex interactions without adding energy or
shifting the initial spectrum toward shorter wavelengths. Independent projection
checks preserve modal energies within3.3e-15FP64/2.1e-5FP32 relative in sampled
phase changes; kinetic energy and momentum remain fixed to floating precision.

The model is the actual public native CompSPH step and package RK2, B7,
NoScheme supports, expanded compatible-energy pairs, fixed gamma5/3 and
u0=3.6 (initial sound speed2). Numerical dissipation/conductivity use the declared
CompSPH coefficients; this is not a fixed physical-Navier–Stokes-viscosity study.
There are no walls, external forces, heat baths, shape detachments or actuator
work. The prescribed step is dt=.04/nx. Selected neighbor/viscosity/partition
branches have their existing native derivative conventions; continuous geometry
remains live. Automatic timestep/topology-membership derivatives are not claimed.

The scalar objective is time-mean dimensionless ideal-gas entropy increase:

J = mean_n [u0/K0 sum_i m_i {log(u_i^n/u0) - (gamma-1)log(rho_i^n/rho_i^0)}].

Density is the actual accepted CompSPH density field, copied from its last
stage; the objective's quadrature and that stage timing are subject to the
matched timestep control. This statistic includes the scheme's modeled viscosity
and heat conduction; it is not an independently certified continuum dissipation
rate. Periodic total gas energy remains conserved while kinetic energy converts
to internal energy. A dissipation-disabled ablation and half-dt controls are queued.

For z_(n+1)=F_n(z_n,phi), the discrete adjoint obeys
lambda_n=F_(n,z)^T lambda_(n+1)+ell_(n,z), with accumulated
sum_n F_(n,phi)^T lambda_(n+1)+ell_(n,phi). Here phi enters the initial condition;
the final initial-state pullback maps its cotangent to all144 phase derivatives.
One forward tangent/JVP instead gives one design direction. The checkpointed
reverse is mathematically backprop through the same finite algorithm, with
bounded tape storage. It is not a different converged-root pressure adjoint.
The existing real IISPH adjoint remains restricted to its qualified Dirichlet
scope; a large closed pressure problem cannot be inferred from this experiment.

All accepted continuous Tensor fields and immutable cloned native CSR metadata
are retained at chunk boundaries. Replay reconnects every continuous input,
including geometry, and rejects any non-bitwise-reproducing Tensor before a
chunk VJP. Cache reset occurs identically in primal/replay. Tiny uninterrupted
trajectories are also checked against segmented primals. First-order products
only; CUDA graph capture is not claimed.

## Qualified initial increments

CPU/CUDAFP32/FP64,1024particles,24controls,H64: checkpoint gradients match direct
unrolling (0CPU; CUDA relative4.7e-15FP64/1.08e-6FP32). All accepted uninterrupted
fields are bitwise equal; objective-sum grouping differs at most5.59e-9FP32.
Two weighted reverse/JVP checks pass each selection. Best independent scalar
FD relative errors1.55e-6–2.58e-6FP64 and .00389–.04094FP32. These use criteria
specified before the retained matrix (1e-3/5e-2); percent-levelFP32 differences
are not high-accuracy full-state derivative evidence. No existing test tolerance
was changed.

4096particles/144controls/H512FP64: every chunk replays bitwise, reverse/JVP
relative errors below5.5e-15 and best independent differences4.48e-7/2.31e-6.
Initial representative4096/H512 and16384/H8192CUDA32 videos register with the
native viewer and fully decode257/184frames. Finite positive saved fields and
exact mass; long saved total-energy drift is at most1.86e-8 and momentum norm
1.68e-8. These are saved-field conservation audits; guards execute at declared
segment endpoints, not a proof about every unsaved intermediate state.

The long baseline is16384particles,H8192,t=2.56,approximately1.28 initial-RMS box
crossings. Its time-mean objective is .18113023, terminal entropy statistic
.30425015 and remaining kinetic fraction .68121179. Density range .93286–1.06590.
The forward and one JVP cost39.77/158.34s in the first scale observation. Active
peer processes exist; timings include host guards and do not certify idle-GPU
throughput. A complete full-gradient adjoint, independent long derivative gate,
optimization and matched forward controls are still in progress. The long JVP
magnitude is unexpectedly large; do not call the optimization qualified from a
stable forward alone.

## Reproduction and evidence

Evidence root: /home/lu26029/dev/warpSPHDevelopment/core/experiments/native-long-adjoint-20261110.
Research sources: experiments/native_long_adjoint_20261110. Frozen ownersr3/r5
have identical ASTs for all11scientific functions; r5 adds saved-gradient and
full-basis audit actions. Source/library/runtime/arguments are in each entry and
summary. Existing byte-pinned Core/frontend native libraries are reused; there
is no fresh C++ compile/install claim. Prior unchanged-owner launch-free,
import-free and installed-without-Warp gates remain separate inherited evidence;
this research harness is not itself a new native kernel capability.

The queue serializes GPU work under gpu.lock and leaves peers alone. Repeated
numerical/timing/optimization evaluations deliberately omit individual media;
representative long/initial/final and physical controls register and record.
Plots in analysis-initial-r1 use saved states. Old sealed receipts/writers are
untouched. Read NATIVE_INVERSE_VALIDATION_HANDOFF.md for live status and next gates.

## Long adjoint capacity checkpoint

The16384/H8192CUDA32 adjoint completes425.57199s,129saved states/128replayed
chunks, all accepted Tensor replays bitwise. Additional peak live Torch
allocations9,551,660,544bytes; this is not process GPU reservation/total VRAM.
Gradient norm248.84094 is unexpectedly large. One cosine direction gives
reverse dot−15.23964 versus JVP absolute15.23994 (the benchmark stored only the
JVP norm; the separate signed audit is required). Primal39.76770s, oneJVP
158.33517s. A144-column sweep is an EXTRAPOLATION of6.333hours, about53.6times
the measured adjoint cost. A complete small24-column comparison is running.
Do not interpret a capacity result or this cost extrapolation as long-gradient
accuracy or successful optimization. New independent signed products and
perturbations are gated before any optimizer. No time/memory comparison is an
idle-hardware certificate.

## Independent long-gradient failure

The saved-gradient auditor exits1 before the queued optimizer. Both signed
reverse/JVP identities pass (relative4.33e-5 and3.01e-7), while ALL independent
central differences fail the predeclared5% relative criterion:

| Direction seed | Reverse | JVP | FD epsilon.01 | FD.003 | FD.001 |
|---|---:|---:|---:|---:|---:|
|171|−4.049799|−4.049623|+.003840|+.012517|−.016823|
|391|+37.985703|+37.985691|+.008047|+.025101|+.028975|

The differences themselves are not converged or independent physical oracles.
They establish that the current products do not resolve a useful finite phase
perturbation at this longFP32 horizon. Agreement between two AD modes alone did
not qualify it. No optimizer/trial update was performed or rescued by widening
criteria. The cause remains under investigation: prefix differences, same-rounded
local step products, uninterrupted cache control, no-dissipation and half-dt
forward statistics are separate tests. Do not assert a native derivative defect
or a chaos diagnosis from this table alone.

The completeCPU64 small24-column gradient costs306.363s, versus23.784s for one
checkpointed adjoint (12.88x); gradients agree7.32e-15 relative. This is an actual
full-column measurement, distinct from the long144-column extrapolation.
