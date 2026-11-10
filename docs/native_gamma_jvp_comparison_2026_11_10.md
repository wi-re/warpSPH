# Gamma forward sensitivity and reverse discrete adjoint

Follow-up to [practical inverse validation](native_inverse_validation_2026_11_10.md).
The comparison uses actual CompSPH + package RK2, 1600 particles, 400 prescribed
steps (dt=0.000075), B7, NoScheme supports and expanded pairs. Target gamma is5/3,
initial gamma1.95; initial specific internal energies are held fixed. Each
trajectory starts with fresh native search state. Continuous geometry stays live;
neighbor membership and other selected discrete branches follow the existing AD
contract. No numerical model, default, native arithmetic or library code changes.

For z[n+1]=F(z[n],gamma), forward sensitivity propagates
s[n+1]=F_z s[n]+F_gamma, with s[0]=0 in this experiment. The terminal loss contracts
its state derivative with s[T]. Reverse mode instead propagates terminal loss
cotangents using F_z transpose and accumulates the F_gamma transpose products.
Both compute the derivative of the same finite timestep algorithm. This JVP is
a forward tangent calculation; a separate continuous adjoint or converged-root
implicit solve is not being substituted for the transient simulation.

Both optimizers include gamma(theta)=1.1+1.1 sigmoid(theta), with unit theta tangent
for JVP and the same chain rule in reverse. They use independent identical Adam
states:200updates, lr .08 for100, .02 for50, .005 for50. Record pre-update loss and
gamma together, plus post-update values, best and last iterates separately.
Audits evaluate both derivatives at shared theta values. Held-out observations
are at800steps. Repeated inverse/difference evaluations omit individual videos;
representative final media are recorded separately and excluded from timings.

## Qualified derivative checkpoint

CPU FP32 H50 and CUDA FP32 H400 sampled gamma1.95/1.72/1.667 have identical
terminal primal velocities in JVP and reverse. Maximum relative gradient
difference is7.40e-7. CPU FP64 H400 products agree to3.11e-15; independent central
differences converge within3.06e-7 relative at the same sampled gamma values.
An initial disposable smoke attempt failed from an unbound temporary deletion in
the primal-only measurement branch, corrected before the frozen research source;
its successor passed. This was a harness error, not a differential/model repair.

## In progress

The200-update CUDA FP32/FP64 independent optimizations and remaining timing
controls are running. Do not infer their final convergence or speed ranking yet.
The first CUDA benchmark is strongly contaminated: reverse total3.15–12.17s,
JVP3.25–13.05s, primal1.07–7.72s. A median across changing peer activity is not an
isolated performance comparison. Per-process occupancy confirms active peer work;
no other process was stopped or messaged. Additional Torch allocation is stable:
about335.7MB reverse versus3.15MB JVP for this1600-particle400-step derivative.
CPU uses one Torch/BLAS thread; measured wall time includes the real native
search/integration and excludes media. GPU jobs run sequentially under the shared
/tmp/warpsph-gpu-coordination/gpu.lock; live memory and per-process activity are
retained. CPU process RSS and additional GPU Torch allocation are distinct metrics.

## Sources and evidence

Core2054c77 and frontendb7664d42 Python implementation is unchanged. Existing
native libraries are hash-verified and reused; no new compiled build is claimed.
Distinct launch/import/installed-without-Warp gates remain the previously qualified
owners' evidence, rather than new gates inferred from a benchmark. Runtime JSON
records all package source hashes, library hashes, arguments and source origins.
Frozen research source99cae7c is in the separate native-backend research Git,
experiments/native_gamma_jvp_comparison_20261110. New evidence is exclusively at
/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-gamma-jvp-comparison-20261110.
Old sealed receipts are untouched. No merge or push.
