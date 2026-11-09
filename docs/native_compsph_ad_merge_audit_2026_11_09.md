# CompSPH AD merge-readiness audit — 9 November 2026

Index: [native frontend plan](../NATIVE_FRONTEND_PORT_PLAN.md).

Subsequent status: the original five CPU failures were repaired in the
[stabilization checkpoint](native_compsph_ad_stabilization_2026_11_09.md).
The diagnosis and measurements below describe the pre-repair state.

The five inherited CPU FP32 failures are cancellation-sensitive reverse-product
checks, rather than unimplemented AD paths. They remain failing under the existing
strict tolerances. This audit diagnoses them; it does not waive them or claim a
numerical repair. Merge readiness takes priority over further performance work.

## Fresh reproduction

A fresh focused native extension, using the production CPU flags and the current
CompSPH force/heating sources, reproduces exactly the five archived failures.
The unchanged qualified core library is loaded explicitly. Both precisions use
the same newly compiled frontend binary, with fresh Warp reference caches.

| Precision | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| FP32 | 518 | 33 | 5 |
| FP64 | 547 | 9 | 0 |

The earlier untouched frontend baseline a01bf33 reproduces the same five failures;
see the solver-family archive. That establishes history, not their benignness.
The new audit adds independent FP64 equations at FP32-rounded inputs, component
and row decomposition, central-difference sweeps and a separate fresh build with
FMA contraction disabled. No GPU benchmark or simulation was started.

## Exact failing products

All five originally fail with an all-ones cotangent. The corresponding weighted
cotangent checks pass when evaluated independently. Each original assertion
reports one offending scalar; continuing past that assertion reveals a few
additional small heating-density residuals.

| Owner / configuration | Derivative | Original failing comparison | Absolute discrepancy |
| --- | --- | --- | ---: |
| Force, Wadsley2008, raw, 2D | reference position [10,0] | native vs Warp | 8.63075e-5 |
| Force, Monaghan1992, omega, 1D | query support [0] | native vs independent equation | 4.14848e-4 |
| Heating, Monaghan1992, raw, 1D | reference density [10] | native vs Warp | 6.31708e-5 |
| Heating, Monaghan1992, renorm, 1D | reference density [10] | native vs Warp | 8.00731e-5 |
| Heating, Monaghan1992, omega, 1D | reference density [6] | native vs independent equation | 4.15023e-5 |

The existing assertion uses `atol=rtol=4e-5`. These are derivative failures;
primal comparisons preceding those assertions pass.

## Why heating fails

For these Monaghan1992 fixtures the viscosity signal S does not depend on density.
With inferred volume, the literal expression includes

```
V_j = m_j / rho_j
Pi_i = (rho_j / rho_bar) * S * (rho_bar / rho_i)
V_j * Pi_i = m_j * S / rho_i
V_j * rho_j = m_j
```

Both the pressure-work and viscosity-work terms are therefore independent of
reference density when the other supplied fields are held fixed. Reverse AD
through the unsimplified divisions and products subtracts nonzero paths which
cancel mathematically. FP32 leaves residuals of order 1e-5 on both backends:

* Raw density [10]: native +3.24241e-5, Warp -3.07467e-5.
* Renorm density [10]: native +4.92873e-5, Warp -3.07858e-5.
* Omega density [6]: native +4.15023e-5, Warp +3.07411e-5.

The independent equation gives zero to roughly 1e-13; native FP64 gives residuals
below 7e-14. Independent central differences over steps 1e-3 through 1e-7 confirm
zero, with subtraction noise at most 1.14e-7 in the recorded components. Explicit
volume is a different contract: its reference-density derivative need not vanish.
A repair must retain that distinction and the existing singular-state behavior.

## Why force fails

The Wadsley position component is -0.78436622 in the independent FP64 equation.
Its seven row contributions have absolute sum 97.25086. Native gives -0.78432846;
Warp gives -0.78441477. Each is within the ordinary tolerance of that independent
value, but their opposite rounding errors exceed the direct native/Warp tolerance.
The independent central difference converges to -0.78436624 at step 1e-6.

The Monaghan support component sums independent output contributions of
+409.51954206 (acceleration), +24.30437758 (retained pressure pairs),
+385.21516448 (retained viscosity pairs), and -824.25917970 (heating), giving
-5.22009558. Native FP32 gives -5.22051048 and Warp -5.22040653. Native FP64 at
these same rounded inputs gives -5.22009558. Central differences converge to
-5.22009537 at step 1e-5 and -5.22009566 at 1e-6. The residual is sensitive to
rounding large intermediate contributions, including accumulation order.

Inputs are away from coincidence and the selected kernel cutoffs; the smallest
radii are 0.09612 and 0.004310 respectively. The selected derivative perturbations
do not change discrete adjacency. For the switched Monaghan case, the smallest
absolute velocity/displacement dot product is 1.74665e-4, rather than a switch tie.
These controls do not indicate a missing branch derivative.

Precision of frozen constants matters when comparing a double evaluation inside
an FP32-configured process. The Wadsley xi value is 2.8213846683502197 through the
FP32 public helper and 2.821384729 in native FP64. Matching the FP64 constants and
kernel-Jacobian precision gives native -0.7843684653307995 versus independent
-0.7843684653308713. Do not mistake that separate constant-rounding effect for an
AD error, or silently use mismatched constants as an exact oracle.

## Compiler control and merge implications

Disabling FMA contraction makes the original Wadsley comparison pass, changes the
heating residuals, and leaves the support failure. It does not fix the suite.
Changing global compiler flags or loosening tolerances is not a justified repair.
The evidence supports a finite-precision stability diagnosis; it is not a proof
of a universal error bound for every input.

The next bounded repair should stabilize the cancelling heating products while
preserving the primal evaluation, explicit-volume derivatives and singular
categories, then address force-product accumulation and validate it against the
independent equation. Any conditioned validation must measure cancellation and
reject missing nonzero derivatives; a broad tolerance increase or blanket xfail
would not close this gate. Keep the strict failures visible until repaired and
qualified on the affected devices/precisions.

Permeable resistance/material actions are standalone boundary APIs. The frontend
currently connects analytic solid-wall provider operations, with no permeability
material coupling in its production source. That coupling and additional CPU
performance work are outside this merge checkpoint. The separate inherited CUDA
FP32 Monaghan checkpoint-history xfail remains an additional integration review
item; it is unrelated to these five CPU operator-AD failures.

Evidence: `frontend-compsph-ad-merge-audit-20261109-r1` under the external core
experiments root. It contains source snapshots, exact diagnostic scripts, JSON
products, finite-difference sweeps, logs/XML, fresh build commands/libraries and
SHA-256 manifests. Frontend implementation pin 723b261, core f10be53, boundaries
5ac7bf1; inherited working changes are preserved. No production code, tests,
tolerances or defaults were changed by this audit. No merge or push was performed.
