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

## Completed CPU cost and convergence controls

Warmed medians of3samples after1warmup, one Torch/BLAS thread, N1600/H400:

| Precision | Primal seconds | Reverse forward+backward seconds | Forward JVP seconds |
|---|---:|---:|---:|
| FP32 |2.3713 |24.2875 |14.9114 |
| FP64 |3.2381 |26.7367 |19.2223 |

Observed ranges are tight: FP32 reverse24.2664–24.3071/JVP14.8829–14.9140,
FP64 reverse26.7000–26.7958/JVP19.2154–19.2382. JVP is1.63x/1.39x faster here.
This one-parameter result does not imply a JVP advantage for thousands of
independent initial-position or mass unknowns; each tangent direction has a cost.

CPU64 state sensitivities at gamma1.72 independently match central differences:
with epsilon1e-7, relative norm errors for positions/velocity/density/pressure/u
are1.88e-7/7.00e-7/9.20e-7/1.45e-7/8.69e-7. Coarser1e-5/1e-6 perturbations are
branch/conditioning sensitive, and1e-8/1e-9 show roundoff growth. All are retained.
The plotted tangent is a material-particle sensitivity, not an Eulerian remap.

An additional scalar Gauss–Newton experiment uses the full velocity-residual JVP
column (unit theta direction), normal curvature sum(j*j), theta step cap.5 and
Armijo1e-4 backtracking. This is a different optimizer from matched Adam; its
convergence improvement is not an intrinsic difference between AD derivatives.
CPU64 reaches the declared loss1e-14 target after5accepted updates/6JVPs:
gamma1.6666666666636623, train4.80376e-23, held-out8.07675e-23. Total147.02s
includes trials and held-out validation, excluding initial target construction.
CPU32 makes5accepted updates, gamma1.6666661500930786, train1.84324e-9,
held-out1.68924e-8, then fails the line search. It does NOT meet1e-14 and is kept
as a stalled result (146.51s). No tolerance was changed to label it converged.
All recorded endpoint masses/energies are positive, mass drift zero; endpoint
energy relative drift is5.40e-7 or smaller inFP32,1.89e-15 or smaller inFP64.

A local FP32 grid at gamma=rounded5/3 plus/minus4ULPs shows nonmonotone losses
1.16e-9–5.08e-9 for nonzero offsets and exact zero at the target. At the stalled
point and+4ULPs, JVP/reverse gradients agree within2.92e-11 absolute. A derivative
of the selected floating arithmetic is not a derivative of its rounding jumps;
these tiny objective values cannot support arbitrary FP64 stopping targets.
This explains the observed local numerical plateau without changing AD owners.
The new target uses direct rounded5/3; the older70update harness rounded truth
through bounded theta to the adjacent FP32 gamma. Compare70vs200 within the new
runs, not their tiny cross-study loss difference. FP64 truth agrees in both.

These completed controls use researchbffd1db. Matched200-update CUDA experiments
are still active; their final curves and comparison must be completed before
I6closeout. The physical dam-break blocker and fixed-before-motion order persist.

## Qualified FP32 matched200-update comparison

Both CUDA FP32 Adam runs finish200updates with identical target, all18initial
tensor fields, best terminal velocity and last terminal velocity arrays. Their
largest gamma difference during optimization is4.768e-7; early floating point
roundoff does not create a material convergence difference.

| Method | Best loss in first70 | Best loss through200 | Best gamma | Held-out800 loss | Last loss after200 |
|---|---:|---:|---:|---:|---:|
| Reverse |4.32577e-8 |1.09826e-9 |1.66666674614 |1.45740e-8 |2.39068e-9 |
| Forward JVP |4.43118e-8 |1.09826e-9 |1.66666674614 |1.45740e-8 |2.39068e-9 |

The last gamma is1.66666436195 for both. Best and last are distinct iterates;
loss does not decrease monotonically under Adam. Reverse/JVP cumulative measured
derivative evaluation times1697.44/893.46s are not a valid speed ratio: GPU peer
load changed between these independent runs. A quieter JVP window fell to3.4s,
but peer activity later returned. The supplement repeats400-step timing blocks.
CUDA64 long checks now pass: products2.14e-15 relative or better; independent
loss differences3.05e-7 or better. Its two200-update optimizations are still
required before the planned full precision closeout. No premature completion.

The profile's gamma derivatives of total momentum and total energy are below
2.76e-17 and9.62e-17 respectively for the three sampled CPU64 states, consistent
with fixed initial masses/velocity/specific energy and the conservation structure.
