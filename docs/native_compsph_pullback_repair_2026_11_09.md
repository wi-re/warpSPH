# CompSPH conditioned FP32 pullbacks — 9 November 2026

The three inherited CUDA FP32 CompSPH force failures are repaired in native and
Warp. The equations, simulation precision, defaults and existing tolerances are
unchanged. Godunov/Inutsuka AD remains deferred until after merging, with the
four known CPU FP32 failures retained explicitly.

## Cause and scope

The error forms inside local inverse-radius pair derivatives. For example,
raw DeltaSPH-viscosity contributions around −262, −188 and +344 cancel to a query
position derivative of 0.30487108134. One old native pair contribution loses
1.50e−4 and the corresponding Warp contribution loses 1.80e−4; widening only
the final reduction or reverse accumulators cannot recover those bits. The old
combined results were 0.30473136902 native and 0.30455017090 Warp. The latter
has disjoint acceptance intervals from the independent equation at the required
4e−5 absolute/relative tolerance. The other failures are the same force law with
renormalization and a CRK Monaghan–Gingold1983 force derivative.

For ordinary Wendland2 pairs in the Monaghan–Gingold1983 and DeltaSPH viscosity
laws, local differential evaluation now uses double working values, Jacobians
and cotangents. Persistent state, inputs, outputs and the forward calculation
remain FP32. This is a bounded local AD repair, not an FP64 simulation default.

The native trace retains the selected periodic image and the declared FP32
regularized kernel Hessian. The wide trace has a checked 1,024-node bound; the
existing general replay keeps its 4,096-node bound. Native VJP and JVP use the
same local differential. The Warp implementation independently recomputes these
two scalar laws and their corrected gradients, with explicit custom pullbacks
that return the original primal values verbatim. Its Hessian keeps the original
FP32 epsilon, rather than silently adopting FP64's epsilon.

Self-pairs, uncertain support cutoffs (eight FP32 machine epsilons), non-finite
inputs/primals, exceptional density/support powers and ambiguous switches retain
the original replay. Large periodic windings also fall back if the fixed-image
reconstruction is uncertain. No solver, pressure-force policy, viscosity model,
support cutoff or reference tolerance is changed; the frozen singular-category
controls below retain their exact classifications.

## Qualification

The source owner selection contains 579 cases per device/precision, before the
later expansion of the existing CUDA graph test:

| Device | Precision | Pass | Skip | Fail |
|---|---|---:|---:|---:|
| CPU | FP32 | 546 | 33 | 0 |
| CPU | FP64 | 567 | 12 | 0 |
| CUDA | FP32 | 553 | 26 | 0 |
| CUDA | FP64 | 574 | 5 | 0 |

The expanded changed-input graph selection passes 21 cases per CUDA precision,
including all three dimensions, retained/unretained outputs, reverse and JVP
for the two repaired laws. Independent Warp regressions detect the two old
reference failures; the old CRK Warp result already lay within the independent
budget, while its native result missed it. All three repaired profiles now pass
both references. Additional native-only regressions exercise the two laws in
1D/2D/3D with independent equations, weighted seeds and JVP/VJP consistency.

Eighty-four frozen backend/case controls, each with six cotangent selections,
preserve pre-repair values and exact NaN/+Inf/−Inf categories across self-pairs,
cutoffs, zero factors, singular densities/omega, switches and periodic images.
All 360 formulation output tensors per precision match bitwise on native CPU
and on both native and Warp CUDA: 2,160 tensors in total. These are forward
preservation checks, not performance measurements.

Full fresh CPU and CUDA extension builds are used for the final runtime gates.
The Core sources are unchanged and its qualified library is explicitly loaded.
Normal offline wheel resolution and pip check pass in a separate installation
with no Warp distribution; wheel Python/native inputs are checked against the
maintained sources. The current installed CPU checks pass 14 independent AD
regressions and 49 complete-run checks per precision (two skips).

Launch freedom, source import freedom and installation without Warp are separate
receipts. The CPU checks pass four complete runs with Warp launches rejected,
six source AD checks with every Warp import rejected, and the installed matrix
above. CUDA full-build/runtime closeout is still pending in this draft.

## Limits and continuation

This does not claim universal FP32 conditioning or repair other viscosity laws,
kernels or all reductions. First-order AD remains the supported contract.
No performance campaign or main merge has been performed for this checkpoint.
The four inherited CPU FP32 Inutsuka reference-position VJPs remain failed and
are deferred with later meshless work by the user's decision. ACSPH/dynGPUSPH
wrappers, permeability coupling and meshless/solve-level adjoints remain deferred.

Baseline pins:frontend `627cf6d`, Core `c2b8aaf`, boundaries `5ac7bf1`. Final code pin and
immutable evidence receipt will be recorded after CUDA runtime closeout.
