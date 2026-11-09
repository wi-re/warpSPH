# Native FP32 finite-range repairs — 9 November 2026

These bounded repairs follow the qualified stable periodic-distance integration.
They preserve numerical settings, tolerances, rank/neighbor policies and backend
defaults. The declared native runtime matrix remains qualified. They do not close
the inherited strict FP32 AD merge gate or certify every finite FP32 state.

## Repaired arithmetic

* Generic `pair_ad::Number<float>` division retains the literal primal quotient
  and normal-range local Jacobians. For finite inputs/nonzero denominator and a
  finite quotient, a zero/subnormal/nonfinite denominator square selects
  `-(a/b)/b` for the denominator partial. Trace layout and node/leaf counts stay
  unchanged. Exceptional-range JVPs use local double intermediates to avoid
  overflow before cancellation; tensor values and stored Jacobians remain FP32.
  `Directional<float>` has the corresponding bounded JVP repair. FP64 and
  zero/nonfinite-primal replay retain the original expressions. Explicit-reference
  quotient policies in `explicit_ad` and PESPH remain unchanged.
* Acoustic star pressure/velocity use normalized positive impedance weights
  only when finite FP32 inputs would create dangerous intermediate products or
  sums. A fixed normalization constant keeps the exact function and derivatives
  unchanged; the guard executes before constructing traced invalid operations.
  Ordinary arithmetic and FP64 retain the original formula. Equal states at
  scales 1e-25, 1e-22, 1, 1e20 and 1e38 now recover pressure, forward products and
  reverse products. Closed-form unequal-state products pass too.
* The general native symmetric spectrum scales large finite FP32 matrices before
  symmetrization/Jacobi rotations and rescales eigenvalues afterwards. The
  original eight sweeps, cutoffs and rank policy remain. This prevents finite
  `(1e38,2e38)` diagonal entries from overflowing merely during `(a+a)/2`.
  FP64 and ordinary-scale arithmetic are unchanged.

Primal scalar arithmetic stays FP32; there is no global FP64 simulation switch.
The generic local trace still cannot store a scalar Jacobian outside its tensor
precision even if a specially weighted final product might be representable.
Full solvers also contain state preparation, force products and manual quotient
products with their own range limits. In particular this increment does not
rewrite every squared denominator or certify a complete extreme-scale flow.

The spectrum repair covers native primal execution. Public AD delegates to the
existing Torch selected-symmetric-inverse rule; its extreme-scale symmetrization
and projected products are separate follow-ups. Unit-scale ill-conditioning and
FP32 inverse storage limits also remain; no arbitrary residual claim is made.

## Qualification

Fresh complete libraries were compiled in separate CPU/CUDA extension caches:
`/tmp/native-fp32-range-cache-{cpu,gpu}-r1`. Native package inputs of final wheels
match the isolated build sources byte-for-byte (208 Core and 211 frontend
`.h/.cpp/.cu` files checked). Sources in the paired checkouts match those inputs.

| Gate | Result |
| --- | --- |
| Ordinary quotient primal/JVP/VJP, each precision | 5,000 profiles bitwise old/new identical; eight invalid controls also identical |
| Ordinary acoustic primal/JVP/VJP, each precision | 5,000 profiles bitwise old/new identical |
| Maintained Core standalone C++/CUDA | 12 passed |
| Maintained frontend scalar C++/CUDA | 2 passed |
| Existing dense/geometry derivatives, CPU | 44 passed, one GPU-only skip |
| Same Core selection, CUDA | 45 passed |
| New public 2D/3D large-matrix inverse/application, both precisions | 4 passed per device, including changed-matrix CUDA graph replay |
| Godunov/Inutsuka/dissipation CPU FP32 selection | 77 passed, 18 skipped, four exact inherited Inutsuka failures |
| Same CPU FP64 selection | 81 passed, 18 skipped |
| Same CUDA selection, each precision | 99 passed |
| CompSPH force/heating profiles, CPU, each precision | 180 passed |
| CompSPH profiles, CUDA FP32 | 177 passed, the same three exact inherited failures |
| CompSPH profiles, CUDA FP64 | 180 passed |
| Actual installed native without Warp, CPU, each precision | 49 passed, two skips |
| Actual installed native without Warp, CUDA FP32 | 49 passed, one skip, one strict inherited checkpoint xfail |
| Actual installed native without Warp, CUDA FP64 | 50 passed, one skip |

The new maintained frontend test path is [tests/native](../tests/native/README.md).
It requires Core headers and a C++ compiler, with CUDA explicit when selected;
Torch and Warp are unnecessary for these scalar checks. The initial GPU CTest
attempt exposed a missing CUDA runtime search path, repaired in the CMake target.
The failed loader log is retained; subsequent real GPU execution passes.

Installed qualification uses new source wheels, a new isolated prefix, the normal
offline resolver and `pip check`; Warp is absent and attempted imports are rejected.
The final-package gate explicitly loads freshly compiled matching native libraries;
it is a warm-library package check, distinct from M1's cold native-JIT install.
Unchanged boundary kernels build through their actual installed path in a separate
cache. The unchanged M1 source launch-rejection and source import-rejection gates
remain separate evidence; no installed result is substituted for either claim.

## Strict merge-readiness blocker

The three CUDA FP32 CompSPH discrepancies remain as described in the
[stabilization report](native_compsph_ad_stabilization_2026_11_09.md). One raw
viscosity component has disjoint strict Warp and independent FP64 acceptance
intervals. Native-only arithmetic cannot satisfy both requirements. No failure
has been hidden, waived or assigned a larger tolerance.

Four additional CPU FP32 Inutsuka reference-position VJP failures occur in linear
volume profiles with solvers 1/4 and orders 1/2. Pre-distance libraries, the frozen
M1 libraries and these repairs reproduce identical failures; CUDA and FP64 pass
the same selection. At order 1 the sampled component is native32 1.6217231750,
Warp32 1.6218528748 and native64 1.6216776344. A central FP64 primal difference is
1.6216755228; this checks native64 AD against its primal, rather than serving as
an independent algebraic derivation. Baseline reproduction and closer FP64
agreement do not waive the strict Warp comparison.

A main-branch merge remains blocked by those strict reference-accuracy questions.
The next merge-readiness work needs coordinated reference/pullback diagnosis,
not tuning a native result to a preferred point in an error interval. Performance
branching remains deferred until integration; no timing campaign was run.
ACSPH/dynGPUSPH wrappers, permeability coupling, meshless/solve AD, unused small
pinv products and legacy full-table boundary work remain outside this increment.

Evidence receipt: `frontend-native-fp32-ranges-20261109-r1` (single-use finalizer).
Final H5 and checkpoint outputs are retained with the receipt.
The two periodic-integration receipts and separate native-pinv-selection receipt
remain immutable. The original periodic worktree and unrelated frontend edits
are preserved.

Qualified implementation checkpoints: Core `c2b8aaf`, frontend `97e14bf`. The immutable receipt is finalized and SHA-verified; never rerun its finalizer.
