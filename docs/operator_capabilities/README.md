# Operator backend capability matrix

Open [the colored matrix](index.html). Machine-readable [matrix data](matrix.json) and [flat CSV](matrix.csv) accompany it.

As of 6 November 2026. Scope: both frontend and core source packages, including serial/tiled and nested/factory Warp kernel definitions.

**Color key:** 🟦 G = actual gradcheck, 🟧 T = toy/oracle/finite-difference check, 🟩 S = accepted simulation steps. Each mode keeps all applicable badges. Unchecked/declared paths remain gray; missing native paths are red. Simulation evidence in a primal cell never applies to its derivative cells.

Backward and VJP are shown separately as requested, but share the reverse implementation. VJP means a weighted cotangent product via autograd, not universal `torch.func.vjp` compatibility. JVP may use explicit APIs or classic forward duals; read each row's scope. `Torch` means a shared Torch route, not a native product kernel.

Inventory: 95 logical rows; frontend: 100 kernels / 184 helper/adjoint definitions; core: 83 kernels / 418 helper/adjoint definitions.

All decorated definitions and source hashes are included in `matrix.json`. Inlined helpers are listed in the matrix source inventory; they are qualified through their owning operators rather than assigned fictitious standalone derivative APIs.

| Category | Repository / operator | Warp P / B / V / J | C++ CPU P / B / V / J | CUDA P / B / V / J |
| --- | --- | --- | --- | --- |
| Adaptive support | frontend / Fused Owen lookup / update / clamp | Torch 🟧T / Torch 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Adaptive support | frontend / Grad-h omega | yes 🟧T / yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Adaptive support | frontend / Hermite sample/table coefficient construction | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a |
| Adaptive support | frontend / Material/tabulated support moments | yes 🟧T / yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟧T / yes 🟧T / yes 🟧T | yes 🟧T / yes 🟧T / yes 🟧T / yes 🟧T |
| Adaptive support | frontend / Owen lattice lookup-table construction | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a |
| Adaptive support | frontend / Owen support moments | yes 🟧T / yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Artificial compressibility | frontend / dyngpusphOperators | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Artificial compressibility | frontend / dyngpusphShifting | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Artificial compressibility | frontend / jstSwitch | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Artificial compressibility | frontend / residual | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Boundary / Liu | frontend / mat | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Boundary / MDBC | frontend / nopenshift | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| CRK | core / Density preparation | yes 🟧T / yes 🟦G / yes 🟦G / unsupported | yes 🟧T / partial 🟧T / partial 🟧T / partial 🟧T | yes 🟧T / partial 🟧T / partial 🟧T / partial 🟧T |
| CRK | core / Moments preparation | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟧T / partial 🟧T / partial 🟧T | yes 🟧T / partial 🟧T / partial 🟧T / partial 🟧T |
| CRK | core / Volume preparation | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟧T / partial 🟧T / partial 🟧T | yes 🟧T / partial 🟧T / partial 🟧T / partial 🟧T |
| CRK | frontend / CRK acceleration and raw heating | yes 🟧T🟩S / yes 🟧T / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| CRK | frontend / CRK raw heating | yes 🟧T / yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟧T / yes 🟧T / yes 🟧T | yes 🟧T / yes 🟧T / yes 🟧T / yes 🟧T |
| CRK | frontend / Coefficient solve A / B / gradA / gradB | yes 🟧T / Torch 🟧T / Torch 🟧T / Torch | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟧T |
| CRK | frontend / Direct compatible work / rate | yes 🟧T / yes 🟧T / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟧T / yes 🟧T / yes 🟧T | yes 🟧T🟩S / yes 🟧T / yes 🟧T / yes 🟧T |
| CRK | frontend / Material-density ratios | yes 🟧T🟩S / yes 🟧T / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Compatible work | frontend / Retained pair-work reduction | yes 🟧T / Torch 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Compressible SPH | frontend / Compressible SPH acceleration / heating | yes 🟧T🟩S / declared? / declared? / unsupported | yes 🟧T🟩S / MISSING / MISSING / MISSING | yes 🟧T🟩S / MISSING / MISSING / MISSING |
| Compressible SPH | frontend / Compressible direct work | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Compressible SPH | frontend / Compressible raw heating | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Compressible SPH | frontend / Expanded compatible-energy partition | yes 🟧T / yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟧T / yes 🟧T / yes 🟧T | yes 🟧T / yes 🟧T / yes 🟧T / yes 🟧T |
| Core SPH primitives | core / Covariance | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Core SPH primitives | core / Curl | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Core SPH primitives | core / Density | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Core SPH primitives | core / Divergence | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Core SPH primitives | core / Explicit density position-HVP block | yes / Torch / Torch / Torch | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Core SPH primitives | core / Gradient | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Core SPH primitives | core / Interpolate | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Core SPH primitives | core / Laplacian | yes 🟧T / yes 🟦G / yes 🟦G / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Diagnostics / layout | frontend / Morton particle ordering | yes 🟧T / n/a / n/a / n/a | Torch 🟧T / n/a / n/a / n/a | Torch 🟧T / n/a / n/a / n/a |
| Diagnostics / layout | frontend / Nearest-neighbor distribution | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Diffusion / delta SPH | frontend / Pointwise assembly / fluid mask | partial / Torch / Torch / Torch | partial / Torch / Torch / Torch | partial / Torch / Torch / Torch |
| Diffusion / delta SPH | frontend / densityDelta | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Diffusion / delta SPH | frontend / viscosityDelta | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Diffusion / dissipation | frontend / conductivity | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Diffusion / dissipation | frontend / diffusion | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Diffusion / dissipation | frontend / dissipation | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Equation of state | frontend / Material EOS / conserved primitives | yes 🟧T / Torch / Torch / Torch | yes 🟧T / Torch 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / Torch 🟧T / Torch 🟧T / Torch 🟧T |
| Godunov / Riemann | frontend / gsph | yes 🟧T / declared? / declared? / unsupported | partial 🟧T / MISSING / MISSING / MISSING | partial 🟧T / MISSING / MISSING / MISSING |
| Godunov / Riemann | frontend / inutsuka | yes 🟧T / declared? / declared? / unsupported | partial 🟧T / MISSING / MISSING / MISSING | partial 🟧T / MISSING / MISSING / MISSING |
| Incompressible moments | frontend / alpha | yes 🟧T / declared? / declared? / unsupported | partial 🟧T / MISSING / MISSING / MISSING | partial 🟧T / MISSING / MISSING / MISSING |
| Incompressible moments | frontend / wallMoment | yes 🟧T / declared? / declared? / unsupported | partial 🟧T / MISSING / MISSING / MISSING | partial 🟧T / MISSING / MISSING / MISSING |
| Linear algebra | core / 1D renormalization inverse | yes / yes 🟦G / yes 🟦G / partial | Torch / Torch / Torch / Torch | Torch / Torch / Torch / Torch |
| Linear algebra | core / 2D renormalization inverse | yes / yes 🟦G / yes 🟦G / partial | yes 🟧T / Torch 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / Torch 🟧T / Torch 🟧T / Torch 🟧T |
| Linear algebra | core / BiCGSTAB workspace recurrences | yes / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Linear algebra | core / Block preconditioner application | yes / Torch / Torch / Torch | yes 🟧T / Torch / Torch / Torch | yes 🟧T / Torch / Torch / Torch |
| Linear algebra | core / CG workspace recurrences | yes / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Linear algebra | core / Symmetric pseudoinverse / fused application | yes / Torch / Torch / Torch | yes 🟧T / Torch 🟦G🟧T / Torch 🟦G🟧T / Torch 🟧T | yes 🟧T / Torch 🟦G🟧T / Torch 🟦G🟧T / Torch 🟧T |
| Meshless / reconstruction | core / closure | yes / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Meshless / reconstruction | core / mfm | yes / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Meshless / reconstruction | core / multigrid | yes / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Meshless / reconstruction | frontend / flux | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Meshless / reconstruction | frontend / meshless | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Meshless / reconstruction | frontend / primitives | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Neighbor search / topology | core / chunked | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a |
| Neighbor search / topology | core / collectNeighbors | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a |
| Neighbor search / topology | core / countNeighbors | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a |
| Neighbor search / topology | core / countVerlet | yes / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a |
| Neighbor search / topology | core / hashCells | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a |
| Neighbor search / topology | core / index | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a |
| Neighbor search / topology | core / radius_small | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a | yes / n/a / n/a / n/a |
| Neighbor search / topology | core / updateVerlet | yes / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a |
| Neighbor search / topology | core / validity | yes / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a |
| PESPH | frontend / Pressure-volume sums / conservative force | yes 🟧T / yes 🟦G / yes 🟦G / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Polynomial reconstruction | core / Polynomial moments / RHS | yes 🟧T / yes 🟦G / yes 🟦G / partial | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T | yes 🟧T / partial 🟦G🟧T / partial 🟦G🟧T / partial 🟧T |
| Pressure forces | frontend / perSidePressure | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure forces | frontend / surfaceAware | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure projection | frontend / contactPressureDiagonal | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure projection | frontend / densityRate | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure projection | frontend / gradientSum | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure projection | frontend / pressureAcceleration | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure projection | frontend / pressureDiagonal | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure projection | frontend / sampledGravity | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Pressure projection | frontend / wallGradient | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Reconstruction | frontend / Mean pair limiter diagnostic | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Shifting | frontend / Sample delta-shift wrapper | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Shifting | frontend / deltaShiftRaw | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Shifting | frontend / implicitShifting | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Shifting | frontend / michelUChar | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Shock capturing | frontend / Wadsley point / neighbor diagnostics | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported | yes 🟧T / unsupported / unsupported / unsupported |
| Shock capturing | frontend / computeM | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Shock capturing | frontend / kernels | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Shock capturing | frontend / vsig | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Surface detection | frontend / barecasco | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Surface detection | frontend / barecascoCone | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Surface detection | frontend / barecascoCover | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Surface detection | frontend / dilate | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Surface detection | frontend / maronne | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Surface detection | frontend / nearestSurfaceNormal | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |
| Utilities / reductions | frontend / Neighbor count | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a | yes 🟧T / n/a / n/a / n/a |
| Utilities / reductions | frontend / sum | yes 🟧T / declared? / declared? / unsupported | yes 🟧T / MISSING / MISSING / MISSING | yes 🟧T / MISSING / MISSING / MISSING |

Source pins:

- frontend: `6917176fcf75aad145999368cec6519ee776f32b` at `/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH`.

- core: `0b81eae89099a9be284b3bfd454f215d56f78491` at `/tmp/warpsph-native-frontend-core`.

Regenerate from the frontend checkout with `python scripts/build_operator_matrix.py --core /path/to/warpSPHCore`; append `--check` to verify generated files. The checked-in `qualification.json` is the reviewed contract mapping; `evidence.json` stores compact outcomes and links to immutable raw run receipts. No simulation, package import or external evidence directory is required to build this documentation.

The interactive row details contain test selectors, run outcomes, limitations and source definitions. A colored cell is evidence for its stated tested subset, not proof of every input/kernel policy or full simulation differentiation.
