# Operator backend capability matrix

Open [the colored matrix](index.html). Machine-readable [matrix data](matrix.json) and [flat CSV](matrix.csv) accompany it.

As of 8 November 2026. Scope: both frontend and core source packages, including serial/tiled and nested/factory Warp kernel definitions.

**Color key:** 🟦 G = actual gradcheck, 🟧 T = toy/oracle/finite-difference check, 🟩 S = accepted simulation steps. Each mode keeps all applicable badges. Unchecked/declared paths remain gray; missing native paths are red. Simulation evidence in a primal cell never applies to its derivative cells.

Backward/VJP is one reverse-mode capability. Cell details retain scalar-backward and weighted-VJP checks separately; the background tier requires both. Weighted VJP via autograd does not imply universal `torch.func.vjp` compatibility. JVP may use explicit APIs or classic forward duals; read each row's scope. `Torch` means a shared Torch route, not a native product kernel.

Inventory: 95 logical rows; frontend: 100 kernels / 193 helper/adjoint definitions; core: 83 kernels / 418 helper/adjoint definitions.

Required native AD gaps: 0; deferred native AD gaps: 4. All ACSPH (generic JST/residual and dynGPUSPH wrappers) is deferred by user direction on 8 November 2026. Deferral does not change capability cells or qualify any missing path.

All decorated definitions and source hashes are included in `matrix.json`. Inlined helpers are listed in the matrix source inventory; they are qualified through their owning operators rather than assigned fictitious standalone derivative APIs.

| Category | Repository / operator | Warp P / B+V / J | C++ CPU P / B+V / J | CUDA P / B+V / J |
| --- | --- | --- | --- | --- |
| Adaptive support | frontend / Fused Owen lookup / update / clamp | Torch 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Adaptive support | frontend / Grad-h omega | yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Adaptive support | frontend / Hermite sample/table coefficient construction | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a |
| Adaptive support | frontend / Material/tabulated support moments | yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟧T / yes 🟧T | yes 🟧T / yes 🟧T / yes 🟧T |
| Adaptive support | frontend / Owen lattice lookup-table construction | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a |
| Adaptive support | frontend / Owen support moments | yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Artificial compressibility | frontend / dyngpusphOperators (deferred) | yes 🟧T / declared? / unsupported | yes 🟧T / MISSING / MISSING | yes 🟧T / MISSING / MISSING |
| Artificial compressibility | frontend / dyngpusphShifting (deferred) | yes 🟧T / declared? / unsupported | yes 🟧T / MISSING / MISSING | yes 🟧T / MISSING / MISSING |
| Artificial compressibility | frontend / jstSwitch (deferred) | yes 🟧T / declared? / unsupported | yes 🟧T / MISSING / MISSING | yes 🟧T / MISSING / MISSING |
| Artificial compressibility | frontend / residual (deferred) | yes 🟧T / declared? / unsupported | yes 🟧T / MISSING / MISSING | yes 🟧T / MISSING / MISSING |
| Boundary / Liu | frontend / mat | yes 🟧T / declared? / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Boundary / MDBC | frontend / nopenshift | yes 🟧T / declared? / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| CRK | core / Density preparation | yes 🟧T🟩S / yes 🟦G🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| CRK | core / Moments preparation | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| CRK | core / Volume preparation | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| CRK | frontend / CRK acceleration and raw heating | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| CRK | frontend / CRK raw heating | yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟧T / yes 🟧T | yes 🟧T / yes 🟧T / yes 🟧T |
| CRK | frontend / Coefficient solve A / B / gradA / gradB | yes 🟧T / Torch 🟧T / Torch | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟧T |
| CRK | frontend / Direct compatible work / rate | yes 🟧T / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟧T / yes 🟧T | yes 🟧T🟩S / yes 🟧T / yes 🟧T |
| CRK | frontend / Material-density ratios | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Compatible work | frontend / Retained pair-work reduction | yes 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Compressible SPH | frontend / Compressible SPH acceleration / heating | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Compressible SPH | frontend / Compressible direct work | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Compressible SPH | frontend / Compressible raw heating | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Compressible SPH | frontend / Expanded compatible-energy partition | yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟧T / yes 🟧T | yes 🟧T / yes 🟧T / yes 🟧T |
| Core SPH primitives | core / Covariance | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Core SPH primitives | core / Curl | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Core SPH primitives | core / Density | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Core SPH primitives | core / Divergence | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Core SPH primitives | core / Explicit density position-HVP block | yes 🟧T🟩S / Torch 🟦G🟧T / Torch 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Core SPH primitives | core / Gradient | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Core SPH primitives | core / Interpolate | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Core SPH primitives | core / Laplacian | yes 🟧T🟩S / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Diagnostics / layout | frontend / Morton particle ordering | yes 🟧T / n/a / n/a | Torch 🟧T / n/a / n/a | Torch 🟧T / n/a / n/a |
| Diagnostics / layout | frontend / Nearest-neighbor distribution | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Diffusion / delta SPH | frontend / Delta density / scalar diffusion | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Diffusion / delta SPH | frontend / Delta velocity diffusion / viscosity | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Diffusion / delta SPH | frontend / Pointwise assembly / fluid mask | partial / Torch / Torch | partial / Torch / Torch | partial / Torch / Torch |
| Diffusion / dissipation | frontend / Artificial-viscosity acceleration | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Diffusion / dissipation | frontend / Conjugate viscous heating | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Diffusion / dissipation | frontend / Thermal conductivity | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Equation of state | frontend / Material EOS / conserved primitives | yes 🟧T / Torch / Torch | yes 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / Torch 🟧T / Torch 🟧T |
| Godunov / Riemann | frontend / Inutsuka Gaussian density / reconstructed force | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Godunov / Riemann | frontend / Simplified Godunov force / thermal work | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Incompressible moments | frontend / Alpha row moment | yes 🟧T🟩S / yes 🟧T / unsupported | partial 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | partial 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Incompressible moments | frontend / Wall position moment | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Linear algebra | core / 1D renormalization inverse | yes / yes 🟦G / partial | Torch / Torch / Torch | Torch / Torch / Torch |
| Linear algebra | core / 2D renormalization inverse | yes / yes 🟦G / partial | yes 🟧T / Torch 🟧T / Torch 🟧T | yes 🟧T / Torch 🟧T / Torch 🟧T |
| Linear algebra | core / BiCGSTAB workspace recurrences | yes / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Linear algebra | core / Block preconditioner application | yes / Torch / Torch | yes 🟧T / Torch / Torch | yes 🟧T / Torch / Torch |
| Linear algebra | core / CG workspace recurrences | yes / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Linear algebra | core / Symmetric pseudoinverse / fused application | yes / Torch / Torch | yes 🟧T🟩S / Torch 🟦G🟧T / Torch 🟦G🟧T | yes 🟧T🟩S / Torch 🟦G🟧T / Torch 🟦G🟧T |
| Meshless / reconstruction | core / closure | yes / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Meshless / reconstruction | core / mfm | yes / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Meshless / reconstruction | core / multigrid | yes / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Meshless / reconstruction | frontend / flux | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Meshless / reconstruction | frontend / meshless | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Meshless / reconstruction | frontend / primitives | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Neighbor search / topology | core / chunked | yes / n/a / n/a | yes / n/a / n/a | yes / n/a / n/a |
| Neighbor search / topology | core / collectNeighbors | yes / n/a / n/a | yes / n/a / n/a | yes / n/a / n/a |
| Neighbor search / topology | core / countNeighbors | yes / n/a / n/a | yes / n/a / n/a | yes / n/a / n/a |
| Neighbor search / topology | core / countVerlet | yes / n/a / n/a | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a |
| Neighbor search / topology | core / hashCells | yes / n/a / n/a | yes / n/a / n/a | yes / n/a / n/a |
| Neighbor search / topology | core / index | yes / n/a / n/a | yes / n/a / n/a | yes / n/a / n/a |
| Neighbor search / topology | core / radius_small | yes / n/a / n/a | yes / n/a / n/a | yes / n/a / n/a |
| Neighbor search / topology | core / updateVerlet | yes / n/a / n/a | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a |
| Neighbor search / topology | core / validity | yes / n/a / n/a | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a |
| PESPH | frontend / Pressure-volume sums / conservative force | yes 🟧T🟩S / yes 🟦G🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Polynomial reconstruction | core / Polynomial moments / RHS | yes 🟧T / yes 🟦G🟧T / partial 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure forces | frontend / Per-side pressure and conjugate work | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure forces | frontend / Surface-aware pressure | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure projection | frontend / Base pressure diagonal | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure projection | frontend / Contact pressure diagonal | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure projection | frontend / Normalized pressure acceleration | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure projection | frontend / Rest-volume density rate | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure projection | frontend / Sampled solid gravity extension | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure projection | frontend / Total gradient sum | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Pressure projection | frontend / Wall gradient sum | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Reconstruction | frontend / Gradient correction moment M | yes 🟧T / declared? / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Reconstruction | frontend / Mean pair limiter diagnostic | yes 🟧T / unsupported / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Shifting | frontend / Manual implicit-shifting edge values | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Shifting | frontend / Michel characteristic velocity | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Shifting | frontend / Raw delta shift | yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Shifting | frontend / Sampling delta shift | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Shock capturing | frontend / Monaghan signal-speed maximum | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Shock capturing | frontend / Read-Hayfield maximum / entropy pair operators | yes 🟧T🟩S / declared? / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Shock capturing | frontend / Wadsley point / neighbor diagnostics | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported | yes 🟧T / unsupported / unsupported |
| Surface detection | frontend / Barecasco cone count | yes 🟧T / yes 🟧T / unsupported | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T / yes 🟦G🟧T / yes 🟦G🟧T |
| Surface detection | frontend / Barecasco cover vector | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Surface detection | frontend / Maronne raw geometric count / public surface flag | yes 🟧T / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Surface detection | frontend / Nearest-surface inherited normal / distance | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Surface detection | frontend / Surface mask dilation / repeated linear mask sum | yes 🟧T🟩S / yes 🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Surface detection | frontend / Two-pass Barecasco normal / count | yes 🟧T🟩S / yes 🟦G🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Utilities / reductions | frontend / General neighbor sum | yes 🟧T🟩S / yes 🟦G🟧T / unsupported | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T | yes 🟧T🟩S / yes 🟦G🟧T / yes 🟦G🟧T |
| Utilities / reductions | frontend / Neighbor count | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a | yes 🟧T / n/a / n/a |

Source pins:

- frontend: `f7e0e83ec3a13b440a0440e505aa29a90e0d6805` at `/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH`.

- core: `4be1b3ca37bfee73a9d8c453682d348b6c2adca5` at `/tmp/warpsph-native-frontend-core`.

Regenerate from the frontend checkout with `python scripts/build_operator_matrix.py --core /path/to/warpSPHCore`; append `--check` to verify generated files. The checked-in `qualification.json` is the reviewed contract mapping; `evidence.json` stores compact outcomes and links to immutable raw run receipts. No simulation, package import or external evidence directory is required to build this documentation.

The interactive row details contain test selectors, run outcomes, limitations and source definitions. A colored cell is evidence for its stated tested subset, not proof of every input/kernel policy or full simulation differentiation.
