# Native FP32 stability screen — 9 November 2026

A quick source-wide screen found one production-path cancellation defect worth
repairing immediately, plus a short queue of reproducible range issues. It does
not justify changing FP32 defaults or increasing existing tolerances.

## Scope and method

Indexed and pattern-screened 488 maintained C++/CUDA source/header files: Core
222, frontend 212, boundaries 54. The 266 headers contain most pair physics;
204 matched arithmetic/reduction/geometry/linear-algebra/reference-policy patterns.
Also inspected the native boundary source generators and protected two-float
arithmetic; retained hashes for 20 generator/build/support sources. Followed
callers of suspect primitives to distinguish production routes from unused and
legacy helpers. This is a heuristic screen with targeted manual review, not a
line-by-line proof of all generated kernels or all numerical inputs.

Disposable CPU and CUDA probes include the actual maintained headers, using
analytic identities at identical stored FP32 inputs. Scale probes use 1, 1e-4,
1e-10, 1e-20, 1e-22, 1e-25, 1e20 and 1e38. The first three scales pass the sampled
quotient, directional, inverse-product and equal-state acoustic identities.
A separate public-API probe checks unit-scale 2D matrices with condition numbers
100 through 300,000 against an independent FP64 inverse of those exact inputs.
CUDA work was serialized under the shared GPU lock; no simulation or timing
campaign was run. Historical paused PID979363 was left untouched.

## Repaired: production 2D renormalization determinant

The native `pinv2x2_warpBackend` full-retained-rank branch computes
`a*d-b*b`. Subtracting the rounded products loses determinant bits for anisotropic
covariance matrices. This affects the production 2D gradient-renormalization
path, not only a compatibility helper. At unit matrix scale, the positive-definite
condition-300,000 fixture has relative inverse error 7.3923e-4 against the actual
stored input. A maintained regression including positive/indefinite matrices
fails on the old library (24 of 40 inverse elements outside the existing 3e-5
check; worst reported relative discrepancy 1.7332e-3).

Core commit `e52b1b7` recovers the product rounding with two FP32 FMAs:

```cpp
square = b*b;
determinant = fma(a,d,-square) + fma(-b,b,square);
```

The existing finite-product guard preserves nonfinite-product replay. FP64,
rank decisions, diagnostic eigenvalues, low-neighbor identity behavior and
absolute/relative cutoffs retain their original code. No precision or tolerance
default changed. Across the five sampled positive-definite matrices, maximum
relative inverse error falls below 6.3e-8. FP32 inverse storage still limits the
residual of an ill-conditioned system: improved inverse rounding does not imply
an arbitrary 3e-5 residual bound at condition 300,000.

Qualification uses fresh focused native dense-owner CPU/CUDA extension caches:
CPU 3 passed/1 GPU-only skip, CUDA 4 passed. The new regression covers retained
positive/indefinite directions, inverse VJP/JVP, and a changed-matrix 2D CUDA graph
replay on a non-default stream. Existing dense rank/FP64/stream checks also pass.
The old-library negative control fails the new regression. Core layout guard
passes. This is an owner qualification, not a new whole-run/install claim.

## Confirmed follow-up queue

| Finding | Reproduction | Used path / priority |
| --- | --- | --- |
| Generic quotient AD squares its denominator | `a=b=1e-22`, denominator tangent `b`: expected JVP/VJP scaled by `b` is -1; pair trace gives -1.0194627. At 1e-25 it gives infinity; at 1e20 it gives zero. Directional quotient gives NaN at the latter two scales. Primal quotient remains 1. CPU/CUDA agree. | Shared `pair_ad` is used by CompSPH, CRK, dissipation and other current products; `Directional` is used by Core differential JVPs. Repair per owner with range-safe arithmetic, preserving deliberate reference/singular policies. High follow-up priority. |
| Acoustic Riemann pressure products overflow/underflow | Equal left/right `rho=p=scale`, zero velocity, gamma=1.4 must return `p=scale`. Solver 0 returns normalized pressure 0.9474506 at 1e-22 and zero at 1e-25 or 1e20, though the requested result is representable. CPU/CUDA agree. | Current Godunov/Inutsuka and Riemann-viscosity paths share `nt_star.h`. Use normalized impedance weighting and equal-state/scale tests; qualify primal and AD together. High follow-up priority. |
| General symmetric spectrum is unscaled | Diagonal `(1e38,2e38)` has finite eigenvalues, but the second native eigenvalue is infinity from `(a+a)/2`. Unit-scale anisotropic general `pinvSymmetric` also shows conditioning-sensitive error (about 1.18e-3 at condition 300,000). | Current general native symmetric inverse/application routes; separate range robustness from unavoidable conditioning/output quantization. Medium follow-up priority; the 2D renormalization repair does not repair this algorithm. |
| Unused C++ small-pinv AD helper forms inverse products first | At `A=1e-20 I`, primal inverse is finite; scaled JVP/VJP identities produce NaN. | No production callers of `small_pinv.h` found. Do not describe this as an active native simulation failure. Low priority unless adopted by a consumer. |
| Legacy monomial edge primitive forms squared asinh argument | `im(1,1,1e-20)` is infinity and at 1e-25 is NaN; independent finite limit is approximately .5. | Legacy monomial edge primitive; Chebyshev path avoids it. Existing user-deferred legacy-table accuracy work remains non-blocking. |

The quotient issue is a finite-intermediate-range failure, not a reason to require
FP64 tensors. Staged divisions, normalized weights and compensated sums/products
can retain FP32 execution. A blanket quotient rewrite is not qualified: explicit
Warp-replay helpers and PESPH private traces deliberately preserve observable
operation order, including singular categories. They need separate validation.
The three earlier CUDA FP32 CompSPH failures remain open; this screen does not
attribute them to these new scale probes.

## Other reviewed patterns and limits

Ordinary serial/cooperative/atomic reductions can lose small cancelling terms;
that observation alone does not establish a new port defect. Keep cancellation
stress and conservation/adjoint identities in the integration checks rather than
changing every reduction globally. Existing reference norm floors, support/rank
cutoffs, signed-zero/NaN branch rules and limiter thresholds are intentional
contracts; no threshold was changed by this screen.

Modern boundary generators already use compensated two-float arithmetic and
conditioned local geometry; that is distinct from deferred raw monomial/table
behavior. No additional production boundary defect was reproduced in this
bounded screen. This is not fresh numerical qualification of every generated
field/material profile. The earlier periodic-distance/cutoff findings remain an
independent integration dependency.

## Next and evidence

Continue M1: reconcile stable-periodic-distance with current Core/frontend/
boundaries on an integration branch before final merge qualification. Include
the compensated determinant checkpoint and retain independent FP32 identities
for shared quotient/Riemann follow-up repairs. Keep the launch-free, source
import-free and installed-without-Warp gates distinct; rerun them on the combined
build. Existing N0–N3 receipts describe their pinned pre-integration baselines.
No final merge or performance branch has been made.

Evidence receipt: `frontend-native-fp32-screen-20261109-r1` in the external Core
experiments root. It retains the complete inventory/source hashes, generator
hashes, CPU/CUDA negative probes, public old/new results, exact commands/build
flags, focused libraries, test XML and source snapshots. Entry commits: Core
348fcbf, frontend b108978, boundaries 5ac7bf1. The paired Core's preexisting pinv
wrapper dispatch patch/test and all unrelated frontend changes remain untouched.


## Qualified follow-up — 9 November 2026

Periodic geometry is integrated and qualified. The bounded shared quotient AD,
acoustic weighting and native large-matrix spectrum counterexamples above are
repaired and qualified on CPU/CUDA in the
[range follow-up](native_fp32_range_repairs_2026_11_09.md), preserving ordinary
arithmetic, numerical defaults and tolerances. The original screen remains the
historical failed control. Its unused/legacy cases, manual derivative quotients,
general conditioning and separate Torch spectral AD ranges are not silently
included in that repair. Strict inherited reference-accuracy merge gates remain.
