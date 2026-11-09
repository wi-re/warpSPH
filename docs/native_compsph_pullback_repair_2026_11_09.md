# CompSPH conditioned FP32 pullbacks — 9 November 2026

The three inherited CUDA FP32 CompSPH force failures are repaired in native and
Warp. The equations, simulation precision, defaults and existing tolerances are
unchanged. The qualified checkpoint is integrated into the local frontend, Core and
boundaries main branches.
Godunov/Inutsuka AD remains deferred until after merging, with its four known
CPU FP32 failures retained explicitly.

## Cause and repair

The error forms inside local inverse-radius pair derivatives. Raw DeltaSPH
viscosity contributions around −262, −188 and +344 cancel to a query-position
derivative of 0.30487108134. One old native pair contribution loses 1.50e−4 and
the corresponding Warp contribution loses 1.80e−4. Widening only the final
reduction or reverse accumulators cannot recover those bits. The old combined
results were 0.30473136902 native and 0.30455017090 Warp; the latter has disjoint
acceptance intervals from the independent equation at the required 4e−5
absolute/relative tolerance.

For ordinary Wendland2 pairs in the Monaghan–Gingold1983 and DeltaSPH viscosity
laws, local differential evaluation now uses double working values, Jacobians
and cotangents. Persistent state, inputs, outputs and the forward calculation
retain their precision. This is a bounded local AD repair, not an FP64 simulation
default. Native VJP and JVP use the same differential. The wide local trace has
a checked 1,024-node bound; the existing general replay keeps its 4,096-node bound.

The Warp implementation independently recomputes these two laws and their
corrected gradients, with custom pullbacks that return the original primal
values verbatim. Both implementations keep the declared FP32 epsilon Hessian,
rather than silently adopting FP64's epsilon, and retain the selected periodic
image. The mean force gradient and gather predictor policy are unchanged.

Final unweighted query-position components are:

| Profile | Native FP32 | Warp FP32 | Independent FP64 |
|---|---:|---:|---:|
| DeltaSPH viscosity, raw | 0.30487537 | 0.30487537 | 0.30487108 |
| DeltaSPH viscosity, renormalized | −2.79393101 | −2.79393196 | −2.79393690 |
| Monaghan–Gingold1983, CRK | 14.37940979 | 14.37940979 | 14.37939839 |

Self-pairs, uncertain origin/cutoff thresholds, non-finite inputs/primals,
exceptional density/support powers and ambiguous switches retain the original
replay. Periodic pairs also fall back when fixed-image reconstruction is
uncertain. No solver, pressure-force policy, viscosity model, support cutoff or
reference tolerance changes.

A final branch audit caught a real counterexample in the initial guard: a frozen
3D pair with support 100 has FP32 q=1.00000008e−7 but wider q=9.99999993e−8.
Promoting that pair crossed the declared near-origin Hessian branch and changed
position cotangents by 1.39e6. An eight-machine-epsilon margin now protects both
the absolute norm floor and normalized origin threshold, as at the support
cutoff. The new independent FP32 declared-Hessian regression passes the original
library, fails the initial candidate and passes the final implementation. Its
oracle intentionally keeps the FP32 branch; the FP64 equation selects the other
side of this non-smooth threshold.

## Qualification

The final force/heating owner suite contains 592 cases per device/precision:

| Device | Precision | Pass | Skip | Fail |
|---|---|---:|---:|---:|
| CPU | FP32 | 547 | 45 | 0 |
| CPU | FP64 | 567 | 25 | 0 |
| CUDA | FP32 | 566 | 26 | 0 |
| CUDA | FP64 | 586 | 6 | 0 |

This includes the expanded 21-case CUDA graph selection with changed inputs,
all dimensions, retained/unretained outputs, reverse and JVP for the repaired
laws. Independent Warp regressions detect the two old reference failures; the
old CRK Warp result already lay within the independent budget while its native
result missed it. Additional native-only regressions exercise both laws in
1D/2D/3D with independent equations, weighted seeds and JVP/VJP consistency.

Eighty-four frozen backend/case controls, each with six cotangent selections,
preserve defined outputs and exact NaN/+Inf/−Inf classifications across
self-pairs, cutoffs, zero factors, singular densities/omega, switches and periodic
images. Twenty frozen origin-threshold backend/example controls pass on each
device. Retained padding outside active edges has no value contract and is
excluded from those sparse-fixture primal comparisons; all input gradients
remain checked. All 360 formulation output tensors per precision match bitwise
on native CPU and on both native and Warp CUDA: 2,160 tensors in total.
These are forward preservation checks, not performance measurements.

The full CPU and CUDA extensions were built in fresh caches. After the threshold
refinement, normal Ninja dependency tracking rebuilt the affected units in those
new caches. Both final native build processes reject all Warp imports. The Core
sources are unchanged and its qualified library is explicitly loaded.

The runtime evidence gates are separate:

| Gate | CPU | CUDA |
|---|---|---|
| Complete-run Warp launch rejection | Four runs per precision | Four runs per precision |
| Changed-owner source Warp import rejection | Seven FP32 checks; six FP64/one skip | Seven FP32 checks; six FP64/one skip |
| Installed owner AD without Warp | 15 FP32; 14 FP64/one skip | 34 FP32/two skips; 33 FP64/three skips |
| Installed complete runs without Warp | 49 checks/two skips per precision | FP32: 49/one skip/one strict inherited checkpoint xfail; FP64: 50/one skip |

The unchanged shared gradient consumer passes 19 focused checks per device and
precision. Normal offline wheel resolution and pip check pass in a separate
installation with no Warp distribution and no editable paths. Wheel Python and
native inputs match maintained sources; full final libraries are explicitly
loaded and package origins are checked against the installation prefix. This
is installed execution evidence; the earlier M1 cold installed-JIT qualification
remains a distinct receipt. No new xfail or tolerance exception was introduced.
Tiny simulation regression loops omit video, stream progress and inspect final
output/restart state. Their timings do not establish performance.

## Limits and continuation

This does not claim universal FP32 conditioning or repair other viscosity laws,
kernels or all reductions. First-order AD remains the supported contract; local
AD performance has not been benchmarked. The four inherited CPU FP32 Inutsuka
reference-position VJPs remain failed and are deferred with later meshless work
by user direction. ACSPH/dynGPUSPH wrappers, permeability coupling and
meshless/solve-level adjoints remain deferred; qualified primal routes stay in
scope. No performance branch or campaign was started.

Baseline frontend: `627cf6d`. Final qualified frontend source: `0b71c03b`;
Core: `c2b8aaf`; boundaries: `5ac7bf1`. These code checkpoints are integrated
into their local main branches. The frontend documentation closeout advances
main separately without changing the qualified runtime sources. Unrelated
working edits and staging remain intact, and the original periodic-distance
source worktree's 22 entry hashes are unchanged.

Immutable evidence: `frontend-compsph-pullback-repair-20261109-r2` under the
shared development workspace's `core/experiments/` directory. Its manifest
covers 3,802 files/2,263,181,981 bytes and is SHA-verified. Never rerun its
finalizer. The separate r1 directory is an explicitly labelled, unsealed
administrative finalization attempt; its failure is retained in r2.
