# Matched native frontend performance, 5 November 2026

A subsequent [native scheme size profile](native_scheme_size_profile_2026_11_05.md)
measures 4K/64K/256K single-GPU CSR costs for 16 method/policy selections with
native neighborhoods. It is a separate current-backend cost breakdown, not a
replacement for the matched Warp/native speedup tables below. All 48 cells
complete; PESPH's small residual Warp pseudoinverse helper is explicitly marked.

Ratios are Warp/native-selection **completed accepted-step intervals**; >1 favors
native. Numerical source is frontend `8c878ac` / core `ec98cc0`, followed by
core `f8b0f51`'s exact-output GPU integer-sort optimization. Unchanged routes
retain their qualified source pins; per-worker archives and library hashes are retained.

| Method | CPU 1 thread, 2D | CUDA, 2D | CUDA, 3D |
| --- | ---: | ---: | ---: |
| Monaghan | 2.01× | 1.95× | 2.39× |
| Monaghan-CD | 2.02× | 1.98× | 2.27× |
| CompSPH | 2.67× | 1.78× | 3.06× |
| CRKSPH | 2.92× | 2.24× | 2.87× |
| PESPH-E | 2.45× | 1.81× | 2.35× |
| PESPH-A · NonlocalThermal | 2.48× | 1.87× | 2.43× |
| GSPH | 2.11× | 1.88× | 2.45× |
| InutsukaGSPH | 2.00× | 1.78× | 2.45× |
| MFM | 1.05× | 2.08× | 1.11× |
| MFV | 0.92× | 2.00× | 1.10× |

CPU: Gresho FP32, N4096, one pinned physical core. CUDA 2D: the same Gresho
policy, N65536 and four pinned host threads. CUDA 3D: Sedov N274625, B7, n_h=4,
initial ambient u=1e-8, dt=1e-5. Gresho uses Wendland4, n_h=4, dt=1e-4.
Five warmup steps precede 20 timed accepted steps; compilation is excluded.
PESPH-A explicitly uses NonlocalThermal heating and ThermalEnergy initialization;
legacy SwiftLocal entropy is not used in these performance rows.
All selected pairs match primary IC tensors, physical/resolved policies and
accepted clocks. Stage attribution uses separate instrumented processes with
the same window. Isolated timings complete the public API call, not just a kernel.

The complete 2D CPU/CUDA matrix includes CSR and actual 1/2/4 chunks for all
ten methods. The 3D matrix has CSR for all ten and all four layouts for
Monaghan, CRK, MFM and MFV: 22 matched backend pairs, plus isolated calls,
exclusive stages and actual GPU-kernel profiles. No selected window failed.

## Regressions and the qualified repair

One-core MFM/MFV public meshless-rate calls are 0.82×/0.70×; MFV's completed interval
is 0.92×. This CPU regression remains explicit. On the separate N16384,
18-core matched configuration, CSR completed intervals improve 22.77× Monaghan,
32.01× CRK, 13.54× MFM and 10.94× MFV. These compare backends at the same
larger size/thread setting; they are not scaling ratios against N4096.
Four-chunk meshless gains are 2.03×/3.64×, with remaining Warp search and
Torch/Python layout/geometry overhead visible in exclusive stages.

Initial native 3D meshless CSR regressed because rows above 64 entries used
one lane for heap sorting. Core `f8b0f51` cooperatively sorts up to 512 entries
using bounded local integer storage and retains the heap fallback above that.
It changes neither floating-point accumulation order nor index widths.
The complete 3D radius call improves 18.15→6.80 ms (2.67×); MFM/MFV completed
intervals improve 61.12→36.78 / 31.78→20.83 ms. Both full CSR hashes and every
saved initial/final field are bitwise identical before/after in all four
2D/3D meshless controls. The 2D radius call remains 0.55→0.54 ms.
CUDA API tests: 15 pass; CPU: 14 pass, one CUDA-only skip. Independent CUDA
32/64-bit integer controls cover extrema, duplicates, padding, high IDs and
the long-row fallback. Both changed HIP units compile for gfx942; the other
60 retain prior compile coverage. No AMD runtime or ROCm host-link claim is made.

## Fluid extension

| Method | CPU 1 thread | CUDA |
| --- | ---: | ---: |
| deltaSPH | 1.76× | 1.29× |
| sun2017DeltaSPH | 1.67× | 1.38× |
| DFSPH | 1.51× | 1.56× |

These are TGV FP32 at the same CPU/GPU sizes and matched 5+20 windows.
Weakly compressible sound speed is fixed at 10; Sun shifting is explicitly
active. Isolated fluid calls measure surface-aware pressure for delta/Sun and
density projection for DFSPH. **IISPH FP32 is excluded**: both unrelaxed trajectories become unstable
and accepted clocks differ. Larger timestep and mean-source removal do not
cure this control; FP64 completes the short window, while default relaxation
fails during initial pressure iteration in both implementations. See NS-06.

## Execution and evidence scope

`WARPSPHCORE_BACKEND=warp` preserves the frontend runtime; core operators and
frontend operators are selected independently before execution. SPH remains
mixed execution. CSR meshless profiles observe native numerical kernels plus
a Torch/Python controller, with no Warp launches; bounded chunk search still
uses Warp and is reported as mixed. This is not a Warp-free whole-solver claim.
Live storage-order hashes are separate from saved ascending-UID exports.
Sixteen maintained RHS/order/stage tests also pass; sorted snapshots alone
are not order qualification.

Raw states, source/library hashes, timings, profiles, failures and figures stay
in external `core/experiments/compressible-soundness-20261105/`.
Research reproduction sources stay in the separate native-backend research Git.
Initial missing-protocol, interrupted-root and missing-validation-callback
measurement attempts are retained and excluded from these selections.
