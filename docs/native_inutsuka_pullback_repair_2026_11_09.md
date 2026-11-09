# Inutsuka/Godunov AD follow-up — 9 November 2026

This is A1 of [the post-port follow-up](../NATIVE_MESHLESS_SOLVE_AD_PLAN.md),
starting from frontend `23de8c7c` / Core `c2b8aaf` / boundaries `5ac7bf1`.
The CPU increment is qualified; CUDA remains queued behind the shared GPU lock.
N0–N3, periodic/range repairs and CompSPH stabilization remain complete.
No defaults, tolerances, xfails, sealed archives or production ACSPH behavior change.

## Diagnosis

The four inherited CPU FP32 failures have the common owner
`tests/test_nativeInutsukaAD.py::test_volume_interface_reconstruction_and_riemann_products`
and exact parameter suffixes:

- `[True-False-1-1-1]`
- `[True-False-1-1-4]`
- `[True-False-2-1-1]`
- `[True-False-2-1-4]`

The ordering is clamp, cubic, reconstruction order, limiter, solver. A complete
144-profile expansion reproduces 19 failures / 125 passes on the merged baseline.
The retained XML names every failing node; this includes a cubic/TRRS pressure
product beyond the four routine linear-volume position products.

For the sampled order-1 reference y-position component, pair (query 3,
reference 5) accounts for almost all the discrepancy:

| Product | Native FP32 | Warp FP32 | Independent equation |
|---|---:|---:|---:|
| Isolated pair | 11.3020582 | 11.3021851 | 11.3020145 |
| Neighbor sum | 1.6217234 | 1.6218529 | 1.6216776 |

The independent equation promotes the *stored rounded inputs*, fixes the selected
periodic image, and evaluates Gaussian second moments and the equal-impedance
PVRS solution. It uses neither implementation's pullback nor a native FP64
execution. The linear-volume moment is `mean(V)^2 + (Delta V / r)^2 h^2 / 4`;
PVRS pressure and speed are the simplified equal-impedance acoustic equations.
Order-2 tests independently compose the interface, reconstruction and limiter.

The first material error occurs in the combined local output pullback, before
neighbor reduction. Individual intermediates (normal, volume moment, Gaussian
weight and star states) have ordinary FP32 relative errors. Force/work position
partials around +637, -511 and -137 cancel to a much smaller pair product, then
cancel across neighbors again. The old native and Warp reverse traces both lose
bits; Warp loses more. This is conditioned differential arithmetic, rather than
a change of the physical equation or an inaccurate neighbor list. A covector
orthogonal to an independently derived position column gives a focused
cancellation identity: both old backends fail the unchanged 4e-5 budget.
Old Warp also fails both aggregate order comparisons.

## Repair and derivative scope

Native VJP/JVP use double local working values and cotangents for finite ordinary
Inutsuka pairs. Persistent input/output/gradient tensors retain their dtype;
the primal implementation remains literal. A lightweight scalar witness runs
both precisions and records every selected arithmetic comparison through the
volume, reconstruction, limiter, clamp and Riemann equations. Wider replay is
used only when the finite branch certificates agree. The wide trace has an
asserted 1,024-node bound; the original general replay keeps 3,072 nodes.

Warp independently evaluates a local double equation and checks explicit
certificates for the same choices. Custom pullbacks keep the original FP32
primal outputs verbatim. Exact ties retain the original operand/branch choice;
branch disagreement selects the original replay. A rejected margin experiment
restored inaccurate old replay at valid zero-gradient ties and is not retained.
Signed finite Gaussian-width algebra remains supported by the existing policy.
This does not claim arbitrary extreme-scale conditioning or higher derivatives.
The bounded eligibility floor is 1e-10 for positive densities/pressures/query
support and absolute Gaussian widths, and 1e-20 for squared separation. Singular,
nonfinite and branch-disagreeing inputs retain the literal differential.

The broad owner suites additionally expose two inherited failures: TRRS with
negative Gaussian width, repaired by the same certified differential, and HLLC
with negative pressure. HLLC has a separate primal defect: the declared pressure
floor creates tiny wave offsets that can disappear when added to velocity;
subtracting velocity then constructs a false zero denominator. The bounded
floor/collapsed-offset path retains the known offsets `-aL*qL`, `aR*qR` and
computes the contact correction in the left velocity frame. Ordinary HLLC
arithmetic is unchanged. This repairs invalid floor primals, rather than
preserving their old NaNs. Independent impedance-weighted floor/gauge equations
and analytic coefficient gradients fail the old C++ and Warp implementations
and pass the repairs in both CPU precisions.

A final composed Godunov check exposes a Core Warp bridge defect: tapes retain
live mutable scalar configuration structs. Enabling the second pass's energy
centring changes the first pass's delayed replay, including an out-of-bounds
read of its one-row dummy acceleration. Core `45fb9e8` snapshots scalar-only
parameter records by value for AD calls. Array-bearing records keep their
existing tensor/field contract; inference calls avoid the copy. A deterministic
composed scalar-map regression fails the original Core and passes FP32/FP64.
Native numerical kernels are unchanged by that Core repair.

## CPU qualification

The final complete frontend library is compiled in a fresh cache and rejects
all Warp imports during construction. Its source inputs match maintained
sources. The same final library runs the expanded owners:

| Gate | FP32 | FP64 |
|---|---:|---:|
| Inutsuka/Godunov owners, independent products, shared Riemann consumers | 579 pass / 27 skip | 594 pass / 12 skip |
| Core scalar-record capture regression | 1 pass | 1 pass |
| Source Warp launch rejection, new native owners | 4 pass | 4 pass |
| Source Warp import rejection, new native owners | 4 pass | 4 pass |
| Fresh installed native owners, Warp absent and imports rejected | 4 pass | 4 pass |

One redundant precision-subprocess test is excluded because both complete
precisions are run explicitly. GPU-only tests are skips on CPU. The separate
source launch, source import and installed-no-Warp gates are not interchangeable.
The new installation uses fresh wheels, a fresh isolated prefix, normal offline
resolution and `pip check`, without editable packages, source PYTHONPATH or
system site-packages. Package origins are checked. All 970 frontend and 520 Core
packaged source files match the checkout; 463 native input hashes match the final
full extension build. This is an installed owner/warm-library gate; unchanged
N0–N3 complete-run/cold-install receipts remain separate.

All 1,152 ordinary native/Warp primal tensors are bitwise baseline-identical
across CPU FP32/FP64. Across 270 frozen branch/backend/cotangent controls, primal
values and NaN/+Inf/-Inf categories remain unchanged; tested singular/cutoff
fallback gradients also match literally. The HLLC floor repair is qualified
separately by its independent finite equation. Weighted VJP/JVP consistency,
aliases, sparse layouts, input versions, branch choices, numerical gradchecks and
two-pass compositions are included in the maintained owner selection.

For a small 7-query/11-reference CPU FP32 linear-volume fixture (one thread),
median native primal/VJP/JVP times are 0.0685/0.4257/0.3605 ms versus baseline
0.0705/0.3626/0.2988 ms. VJP/JVP overhead is about 17%/21%; the primal difference
is within run noise. Unique saved tensor storage is unchanged at 1,850 bytes.
The local wide trace occupies 35,848 bytes versus 64,520 bytes for the original
float trace's conservative bound. These are bounded operator measurements,
not simulation scaling results or a tuning campaign.

## Evidence and next action

Evidence is retained under
`warpSPHDevelopment/core/experiments/frontend-native-meshless-solve-ad-20261109/a1-cpu-r1`.
The receipt records exact commands, source commits/diffs, wheel/source hashes,
library hashes, baseline failures, independent controls and failed candidates.
Earlier sealed evidence and finalizers are untouched.

CUDA compilation, changed-input graph replay, both-precision owners and the three
runtime gates remain pending the shared lock. The existing queue is the sole GPU
worker for this chat. No peer process is stopped and no peer messages are sent.
After A1, implement actual MFM and MFV geometry/reconstruction/flux/rate/temporal
products, then residual/transpose solve adjoints with explicit convergence and
ACSPH history/gauge reuse contracts. No merge or push is authorized.
