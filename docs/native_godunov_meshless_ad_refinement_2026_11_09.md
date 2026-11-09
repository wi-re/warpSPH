# Native Godunov refinement and meshless AD

Follow-up to the completed native port, from frontend23de8c7c / Corec2b8aaf.
Plan: [native meshless/solve AD](../NATIVE_MESHLESS_SOLVE_AD_PLAN.md).
This report supplements the initial
[Inutsuka CPU repair](native_inutsuka_pullback_repair_2026_11_09.md).

## Qualified A1 CPU refinement

Current complete-library owners pass589 tests in FP32 and604 in FP64, with
27/12 device/precision skips and one redundant precision subprocess excluded.
Independent products, exact/rounded contacts, alias and branch controls are
included. Source import rejection, source launch rejection, and actual installed
execution without Warp each pass19 tests per precision. These remain distinct
gates. The installation uses fresh wheels, normal offline dependency resolution,
`pip check`, no Warp distribution, isolated Python, and native extensions freshly
built from the installed source. Package origins are checked under the prefix.

Verified immutable evidence:
`frontend-native-meshless-solve-ad-20261109/a1-cpu-r2` in the development evidence
workspace. It includes exact source archives, library hashes, wheels, logs/XML,
pre-repair failures and scripts. The earlier a1-cpu-r1 archive is unchanged.
Full CUDA capability gates are still pending; focused CUDA owners pass both
precisions. No merge or push is authorized.

### Conditioned reductions

FP32 Inutsuka cotangents now accumulate in double through the neighbor reduction.
True input Tensor identities are combined before the final Float32 cast; labels
are captured at forward, because unpacked saved tensors can be different Python
objects. One native pointwise cast handles all active inputs. JVP/primal outputs
retain their declared types. Warp's query Gaussian-width shadow is hoisted out
of the pair loop so its cotangent accumulates before conversion.

Wide local scalar parameters use the same rounded inputs as the original scalar
ABI. Stored primal arithmetic is preserved. The added cubic/acoustic equation
independently checks the inherited rarefaction-width failure. Focused CUDA
Inutsuka qualification passes314 FP32/323 FP64 tests (9 FP32 gradcheck skips),
including changed-input graphs.

### Godunov kernel partials and reconstruction contacts

The additional CUDA FP32 HOCT4 and viscosity failures reproduce on the original
baseline. Independent 1D equations expose cancellation in the viscosity mixed
support partial and in the regularized Hessian coefficient. Equivalent stable
forms preserve the declared regularization. Core uses AD-only private helpers;
the public derivative-valued forward functions retain their original bodies.
Native derivative metadata can retain Float32 regularization in a wider trace.
The independent standalone kernel regression fails the old header.

Conditioned 1D HOCT4/viscosity Godunov pairs use guarded double local products.
The guard retains finite/range, kernel, limiter, floor, solver and shock controls.
The final viscosity failure also exposed rounded reconstruction contacts. At the
exact CUDA-rounded inputs, two density reconstructions land exactly on an FP32
clamp endpoint while their double equations lie inside. A sampled density-gradient
bar was0.01736777 from literal replay versus0.015747937 from the independent
interior equation. Neither implementation is an independent oracle.

The pullback resolves only explicitly scoped reconstruction-clamp contacts by
the wider equation when the FP32 comparison is an exact contact and the wider
comparison is within `4*eps32` relative to its endpoint. All other decisions must
match. Genuine exact contacts retain the existing right-operand tie convention;
singular/nonfinite and nonmatching cases retain literal replay. This bounded AD
convention preserves the stored FP32 primal. A captured-input regression fails
both previous pullbacks while its exact-contact controls pass before and after.

The weighted consistency test removes the exact uniform-translation null
direction and accumulates its dot products in double. Its earlier FP32 dot could
fail even with rounded independent gradients. Tolerances are unchanged; native
values are checked against equations rather than tuned to Warp. Focused CUDA
Godunov owners and new independent regressions pass both precisions. Full-library
CUDA provenance and isolation gates remain active work.

All120 ordinary Godunov primal tensors per CPU precision are bitwise identical
to the merged baseline (240 total). Initial Inutsuka bitwise/branch evidence is
retained separately. No numerical defaults or simulation settings were changed.

## Meshless implementation checkpoint

The actual public route is the ConservedLagrangian stage lifecycle through
`prepareStage`, native geometry, frontend `computeRates` and Core's prepared
native passes. It is distinct from the historical exact-delta adapter.

Native first-order products cover moments, least-squares gradients, selected
limiter extrema, material Riemann flux and conserved rates. The primal passes
remain shared. Local traces are bounded independently of neighborhood size.
Positions, supports, periodic bounds, number volume, moment inverse and condition
beta retain continuous dependencies. CSR membership, admitted pairs and selected
limiter/fallback/floor/retry branches are controls. Higher derivatives remain
explicitly unsupported.

Initial scope is full-rank, nondeficient, single-population CSR with closure none,
six smooth kernels (Wendland2/4/6, Cubic, Quintic, B7), orders1/2, and a prescribed
timestep. MFM/MFV are tested separately. Frontend per-particle gamma and device
timestep products are included. Existing pointwise Torch EOS AD is composed with
Torch diagnostic products; native forward inference remains fused. Projected
closure, chunked/distributed geometry, rank changes and automatic timestep AD
remain explicit until their own increments qualify.

Initial complete CPU Core tests77, import rejection77 and launch rejection36/40
pass. Actual frontend stages and two-step Hancock/SSPRK/KDK maps pass both CPU
precisions, including FP64 numerical products. Mixed legacy consumers pass113
checks with3 skips. The separate expanded matrix now passes133 CPU checks, with
4 CUDA graph checks pending. It covers smooth-kernel composition, active fallback,
active MFV mass cap, retry, pressure floor and configuration controls. Forced
fallback found and repaired a missing `1/h` in the radial-gradient primitive's
radius derivative; independent equations detect the old products. Expanded
complete-library, installed and CUDA gates are still required for that repair.

Prepared CUDA graph tests retain the full continuous moment/inverse/volume chain;
rank is a checked precondition outside capture. The ordinary geometry builder's
host rank checks remain outside its graph contract.

A bounded N27/D3 FP32 CPU sample measured MFM primal/VJP/JVP at
0.428/3.683/2.772ms, MFV at0.440/3.887/2.833ms; saved unique tensor storage was
13,327 bytes. The flux trace has3072 nodes (64,520 bytes FP32 /101,384 FP64), plus
local field storage. CUDA allocation/runtime qualification is pending. This is
AD practicality evidence, not a tuning campaign.

## Remaining work

Finish current complete-library CUDA and distinct isolation/installed gates,
qualify the expanded fallback repair, retain fresh receipts and commit qualified
increments. Then implement solve residual/JVP/VJP/transpose actions and validated
adjoints, including convergence, gauge, tolerance and history contracts. Inspect
ACSPH dual time for reuse and an isolated feasibility test; production ACSPH
behavior and full native-wrapper porting remain outside this task.
