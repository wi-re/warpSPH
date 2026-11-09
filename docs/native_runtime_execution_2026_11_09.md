# Native execution owners — 9 November 2026

The periodic Monaghan Gresho fixture now completes initialization, three accepted
steps, diagnostics and final H5 output with every attempted Warp import rejected.
FP32/FP64 CPU and CUDA final positions, velocities, supports, masses, density, pressure,
energy, entropy, alpha, UID/kind/material fields and energy trajectories are
bit-for-bit identical to the same native computation using the established Warp
host/type runtime. This is the first bounded complete native-runtime route, not
all solver/configuration routes or an installed-stack qualification.

Support omega/psi0/lattice and viscosity/heating/conductivity entry points now
load native OperatorSpecs without importing their reference kernels. The reference
kernels remain in private Warp owners; host function bodies and declared extra
roles are preserved. Optional switch-helper/per-side-pressure imports move to
exactly the branch that calls them, retaining the registry's actual functions.
No native C++ arithmetic, settings, tolerances or derivative restrictions changed.

The paired core repair0f3406c exposes pure tensor-argument caches, exact host
support/packing constants and the public Verlet dispatcher (including backend=)
to native callers. Exact all-kernel/dimension comparisons preserve both the raw
host scale leaves and intermediate packing-product rounding. Its preexisting
renormalization inverse patch remains uncommitted and unchanged.

Qualification:

- 6 maintained fresh-process gates: bootstrap/runner/configuration/API parity,
  independent native support equations/address widths/derivatives and complete
  runtime/state/output parity in both CPU precisions.
- Support/Owen reference contracts:186 passed /5CUDA skips in FP32; FP64 combined
  support/import gates190passed /5CUDA skips.
- Dissipation primal/reverse/forward reference contracts:1029passed /51CUDA skips
  in FP32. One historical assertion still expected forward-only behavior; the
  same failure was reproduced at a01bf33 before these owner splits. Its chunked
  primal checks remain; the dedicated already-qualified AD suites verify derivatives.
- 4 core host-helper/Verlet gates, including blocked imports and exact constants.

CUDA native-runtime FP32/64 parity also passes: four fresh complete runs, both runtime selections, all saved fields/energies bitwise equal and final H5 verified. Broader native-only
solver routes, grid/graph integrations and installed execution without Warp remain
pending N2/N3. Meshless AD, solve adjoints and all ACSPH/dynGPUSPH wrappers remain
deferred. No speedup follows from these import tests: cold compilation and tiny
instrumented timings are not a performance comparison.

Reproduce the complete import-rejected probe with native core/backend/frontend
settings using tests/native_run_probe.py. It also runs independently against an
installed package. tests/native_owner_probe.py runs selected existing owner
contracts with a strict Warp import blocker. Evidence is retained under
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/frontend-native-execution-owners-20261109-r1`.
