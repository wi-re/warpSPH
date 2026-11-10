# Native AD timing audit and IISPH launch reduction — 10 November 2026

The unusual timings contain both measurement limitations and real implementation
costs. They are not evidence that CUDA is generally slower. The earlier table
used tiny correctness fixtures, different CPU/CUDA sampling protocols and no
established rounded-input identity. Its process inventory was not an idle-device
certificate. This audit records active peers (often 55–96% sampled GPU use);
no peer was stopped or messaged. Absolute GPU ratios remain contended observations.

## IISPH: excessive launch count confirmed and reduced

These counts belong to the opt-in native IISPH implicit-adjoint solve, not a
simulation campaign. Its five particles have only four free pressure unknowns.
Eager GMRES recomputed fixed geometry/source fields on each matrix action and
used many separate small Torch operations for Arnoldi, QR, guards and convergence.
A profile found 787 primal kernels and about 1,700 for either complete product.
The kernels themselves summed to only 1.2–3.2 ms; host submission, synchronization
and peer scheduling occupied much more of the wall time. The primal profile had
17 scalar reads; each product had 29. Parent/operator profiler device times overlap
with their kernels and must not be added together.

Frontend code increment **438dcbf5** makes two bounded changes:

- Default GMRES prepares fixed-parameter fields once per primal solve. Its
  arithmetic/settings, convergence policy and independent residual checks stay
  intact. AD residual evaluation still rebuilds every continuous geometry,
  coefficient, RHS and pressure dependency; no continuous dependency is detached.
- Explicit `linearSolver='dense'` assembles and LU-factorizes the tiny free matrix.
  It reuses the factors for tangent and true transposed adjoint solves. The generic
  foundation independently checks the original root/JVP/VJP residuals. A singular
  factorization raises. This option has quadratic storage and is intended for
  small systems/diagnostics; GMRES remains the default. Production Jacobi is unchanged.

A warmed CUDA profile, with identical rounded inputs and the same native libraries:

| Strategy | Primal kernels | Complete VJP kernels | Complete JVP kernels |
|---|---:|---:|---:|
| Original eager GMRES | 787 | 1,689 | 1,680 |
| Cached-field default GMRES | 711 | 1,617 | 1,613 |
| Explicit tiny-system LU | 121 | 414 | 260 |

LU reduces counts by 85%/75%/85%. It is a bounded mitigation, not a scalable
matrix-free solver optimization. The iterative path remains launch-heavy.
The next scalable target is prepared state actions plus fused Krylov workspace/
bookkeeping, retaining original-residual verification and separate transpose policy.
Removing verification or returning a root gradient at an iteration cap is not an
acceptable speedup. Batching basis actions can further reduce dense setup launches.

Matched CPU batched medians (ms; each product includes its primal):

| Strategy | Primal | VJP | JVP |
|---|---:|---:|---:|
| Original | 3.240 | 6.645 | 9.940 |
| Cached-field GMRES | 2.339 | 6.034 | 9.548 |
| Tiny-system LU | 1.304 | 3.217 | 3.315 |

Corresponding contended CUDA medians varied substantially (original
15.4/43.3/19.0 ms; cached 5.7/13.6/18.6; LU 5.9/17.6/15.9). They do not establish
an isolated wall-time speedup. Kernel counts and source/resource differences are
the useful conclusions. For four unknowns, retained LU/pivots add 80 FP32 or
144 FP64 data bytes; matrix/basis/factorization temporaries and allocator rounding
are additional. The factor closure is not counted by saved-tensor hooks. General
factor storage is O(n_free²), so this is not a large-system default.

Seven focused cases cover both strategies against independent dense equations,
FP64 directional differences, weighted VJP/JVP consistency, three composed steps,
control replacement and singular rejection. All seven pass CPU/CUDA FP32/FP64
at each separate source-import rejection, source-launch rejection and real normal
installed-without-Warp gate. No tolerances were changed. Default cached GMRES
primals, VJP and JVP are bitwise the pre-change capture in all four device/dtype
combinations. That is a sampled preservation claim, not an all-input assertion.

## Meshless: reverse kernel cost and undersized launch

For N=27, a row launcher issues one 128-thread block with only 27 active row
threads. The flux product carries a local reverse tape. The exact compiled FP32
3D flux kernel uses 74,528 stack bytes/thread and 255 registers for VJP, versus
9,264 bytes and 240 registers for JVP. `LOCAL:0` in cuobjdump does not mean the
stack has no local-memory cost. SASS contains local loads/stores and a very large
instruction footprint. Capacity is bounded but replay is still expensive on CUDA;
JVP propagates tangents without that reverse tape.

In the audit, the reverse flux kernel alone took 10.7–14.2 ms at N=27; the JVP
flux kernel took .67–.77 ms. These are profiled device intervals under contention,
not isolated throughput measurements. They establish real device work rather
than a host timer/synchronization omission.

A bounded size control used 64 disjoint CSR replicas of the same fixture
(N=1,728, shared domain bounds). CPU/CUDA single-call VJP medians changed from
3.66/16.03 ms to 167.35/25.33 for MFM and 3.83/16.15 to 179.23/21.36 for MFV.
This demonstrates why the tiny-fixture ranking cannot be extrapolated. It is an
occupancy/work-amortization probe, not a physical resolution sweep or an idle
hardware crossover claim. Trace layout/replay and instruction footprint are
concrete optimization targets; no accuracy-reducing tape changes were promoted.

## Inutsuka A1: genuine FP32 repair cost, uncertain exact multiplier

The correction certifies literal versus wider branch decisions, then evaluates
accepted local differentials in FP64 and uses wider cotangent reduction. The
compiler evidence is specific to the FP32 2D CSR product:

| Kernel | Before | After A1 |
|---|---:|---:|
| Reverse stack bytes/thread | 64,856 | 102,208 |
| Tangent registers | 172 | 255 |
| Tangent stack bytes/thread | 0 | 176 |
| Static reverse instructions | 77,792 | 154,576 |
| Static tangent instructions | 25,056 | 85,864 |

Static counts include runtime branches, not the number executed by every pair.
The sampled FP32 reverse kernel rose from 8.81 to 14.90 ms; tangent .168 to
1.072 ms. The FP64 before/after tangent control remained .536/.535 ms; reverse
was 12.94/12.36 ms. Wider arithmetic, certification and larger generated kernels
are real costs. Contention and host overhead prevent treating the historical
1.83x/3.19x total-time factors as stable constants. CPU batched FP32 products rose
more modestly (.418/.330 to .478/.399 ms in the first matched audit).

A future optimization should preserve independent-equation accuracy, wide
reductions and exact selected-branch certificates while reducing repeated
certification, tape/local-memory traffic and compiled instruction footprint.
Reverting to the inaccurate FP32 pullback is not an acceptable performance fix.

## Protocol and retained evidence

Each case uses CPU-generated, bit-identical rounded tensors transferred to CUDA;
input SHA256 and native library hashes are recorded. Both devices use 10 warmups,
7 interleaved synchronized singles and 5 groups of 3 calls, preallocated seeds
and one CPU math thread. Profiles are separate from timing samples. Device sums
use only Chrome `kernel` events. GPU work is sequential under the shared lock.
New measurements do not overwrite the 9 November receipts or their finalizers.

Code: frontend 438dcbf5, Core 0ad1b0b; exploratory source commit
5afbfa66d12c3f0f2962cf6d55b70956070a447b in the independent native-backend research
repository. No Core C++/CUDA input changed: qualified libraries are reused with
explicit hashes, rather than claiming a new extension rebuild. The fresh normal
wheel installation verifies current Python origins/content and has no Warp
package; pip check passes. Core/frontend native source provenance remains the
qualified 9 November source/library receipt.

Raw samples/profiles, SASS/resources, exact commands, captures, gate XML, wheels,
source snapshots and a checked SHA256 manifest are retained separately at:
/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-ad-timing-audit-20261110/r1.
No simulation was launched, no production solver settings changed, and no merge
or push was performed. Uncontended GPU performance qualification remains open.
