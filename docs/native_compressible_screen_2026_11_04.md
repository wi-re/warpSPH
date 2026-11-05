# Compressible native screen — 4 November 2026

Historical pre-repair screen. The [5 November implementation checkpoint](native_frontend_merge_candidate_2026_11_05.md)
repairs both discovered defects and completes all 30 native rows. The field-gate
counts below are retained diagnostics, not the current acceptance verdict.

Finished 30 fresh CUDA backend pairs (60 runs) in 26.8 minutes,
plus the optional synchronous-error recheck recorded separately.
Baseline source: frontend `cc6e0a2`, paired core `942c751`, both clean and
committed before launch. Reused `dd57b79` / `e14cc90` native binaries;
intervening source differences are documentation only.

All 30 all-Warp controls complete. Native completes 28/30 rows;
12/28 comparable endpoints pass the unchanged per-field scaled
`2e-4` gate and 16/28 fail. All comparable initial states pass
that gate; initialized fields are not universally bitwise identical.

| Case | Methods | Native completes | Endpoint gate passes |
| --- | ---: | ---: | ---: |
| linearWave | 10 | 10/10 | 10/10 |
| sod | 10 | 8/10 | 1/8 |
| sod2d | 5 | 5/5 | 1/5 |
| sedov1d | 3 | 3/3 | 0/3 |
| sedov2d | 2 | 2/2 | 0/2 |

- **Execution failures:** native Sod PESPH-E and PESPH-A stop during warmup:
  `PESPH number-density support constraint did not converge`. Their Warp
  controls complete. A synchronous-CUDA recheck localizes PESPH-E to
  initialization's `refreshPESPHState(..., solveSupport=False)` assertion;
  the message alone does not establish an exhausted Newton iteration budget.
  PESPH-E completes the selected 2D Sod row. This remains an unresolved
  main-track usability failure; no iteration/tolerance change.
- **Largest shock metric changes:** Monaghan density-volume-weighted L1 is
  +5.98% in 1D Sod and +8.72% in 2D.
  CRKSPH passes both Sod field gates but its 2D Sedov density-error metric is
  +1.28%; max position/velocity differences are 0.109/0.207.
- **Close derived values still have field failures:** 1D Sod CompSPH, MFM,
  MFV, GSPH and InutsukaGSPH density-error changes are below 0.04% in magnitude.
  Sedov 1D density-error changes: MFV -0.00263%,
  MFM -0.00019%, CRKSPH +0.02557%.
  Sedov 2D MFM: +0.02354%.
- **Conservation:** maximum absolute native endpoint relative energy drift
  is 1.67e-06. Existing diagnostics and supplementary float64 summation
  of stored FP32 states are both retained. Energy conservation does not waive
  endpoint field failures. Wave PESPH-E normalized error increases 32%, but
  the absolute velocity-error increase is only 2.87e-6; its field gate passes.

Original full resolution/endpoints, CFL policies, independent ten-step warmups,
alarms and methods were preserved. This was a functional single-GPU FP32 screen,
not matched performance qualification. First-accepted-interval dispatch is
verified for every completed run; SPH routes remain mixed. Native selection
must not be interpreted as a blanket fully native solver claim.

The existing 1D Sod sampler has duplicate left/right UIDs on both backends.
Comparisons preserve stable UID occurrence/input order and check unchanged UID
sequences. Unique global identity is unqualified for that sampler; the failed
new uniqueness observer is retained. No sampler or numerical production code
was changed during this screen. FP64 Noh/Kidder, 3D and multi-material scene
coverage remain outside this subset; HIP has no new runtime coverage.

Full evidence and compact `summary.csv` / `summary.json`:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-compressible-short-subset-20261104/`.
Research reproduction/report: `experiments/frontend-operators/compressible-short-subset-20261104/`
in the external native-backend research repository. Historical exact-input
comparisons are retained separately; fresh same-source controls are primary.
