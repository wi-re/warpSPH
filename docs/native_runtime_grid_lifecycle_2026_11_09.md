# Native runtime grid and lifecycle qualification — 9 November 2026

The declared source-runtime matrix now covers complete 2D/3D periodic runs,
sampled and modern polygon analytic walls, fixed-support grids, changing grid
replay, whole-step graph recapture and checkpoint continuation without Warp
imports. Installation without Warp remains the separate N3 gate.

The first 3D PESPH startup blocker was the missing pure public compact-grid
builder. Its existing Torch geometry, sorting, collision buckets and descriptor
layout are preserved. Only the two key/hash launches select the existing native
C++ fixed_grid_keys operator. Pure grid helpers and fixed/graphed builders are
exported in the native namespace. Every descriptor field matches the Warp
reference exactly in dimensions 1/2/3, six support modes, hash lengths 1/7/4096,
empty roles and fixed layouts, in both precisions on CPU/CUDA. CUDA replay
changes positions and clones outputs before comparing a fresh eager rebuild.

Named native cases now import their selected owner. The 53-name builtin catalog
matches the full reference registry (52 modules), retains custom overrides and
keeps CLI help free of unrelated kernel owners. The reference Morton declaration
is optional; its kernel AST is unchanged. Native boundary/layout admission no
longer imports deferred ACSPH classes. Already-loaded ACSPH classes retain their
existing admission. Checkpoint identities admit the native scalar records with
the same keys/fields/values and strict undeclared-field rejection.

| Gate | CPU FP32 / FP64 | CUDA FP32 / FP64 |
| --- | --- | --- |
| Complete runtime base matrix | 34 passes + 2 skips each | 35 passes + 1 skip each |
| Supplemental support-grid / SPH checkpoint / body-pose checks | 15 passes each | 14 passes + 1 strict xfail / 15 passes |
| Exact dynamic/fixed grid layout | 2 precision tests, three runtime/operator combinations each | Both precisions, three combinations, actual changed-grid graph replay |
| Affected layout/continuation/reference contracts | 96 passes + 1 skip each | Source-runtime CUDA lifecycle checks above |
| Selected-case catalog | 2 passes | Same host metadata |

All eight periodic schemes run in 3D. Managed MFM/MFV checkpoint continuation
covers dimensions 2/3 and closure off/project with its bitwise contract. The
whole-step graph gate observes capture, replay and rebuild recapture, then exact
eager state equality. All complete-run fixtures check actual C++ dispatch,
accepted state/time, positive fluid density/support, energy bounds and final H5.

One standard Monaghan CUDA FP32 restart has an inherited alpha0s-history
limitation: 1/144 entries differs by 0.0009118517627939582. It reproduces exactly
on untouched frontend c161379 using the identical qualified native library and
Warp host runtime. The new regression is a strict expected failure only in that
configuration; CUDA FP64 and both CPU precisions pass. No tolerance was widened.
Standard PESPH restart intentionally refreshes finite-tolerance derived fields;
its existing policy is retained. The explicit liquid fixture startup dt matches
its maximum, so restart does not repeat a different startup step.

No C++ source, solver formula, numerical default or existing tolerance changed.
The source proof preserves the Morton kernel AST. Qualified unchanged libraries
were reused; a redundant frozen-path rebuild was stopped, then the affected
cache objects restored before final qualification. Library hashes are retained.
Fresh reference caches were used. Cold tiny loops stream progress, omit video
and retain wall/step timings in logs; these are correctness gates, not accepted
throughput measurements. Earlier matched 2D/3D boundary benchmarks remain the
performance evidence. Failed exploratory controls are preserved in the archive.

Next: remove unconditional Warp dependencies and qualify actual wheel installs
in isolated CPU/CUDA environments without Warp. Legacy full-channel tables,
ACSPH/dynGPUSPH, meshless AD and solve-level adjoints remain deferred.
