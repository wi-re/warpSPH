# Native frontend — start here

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).

## Baseline

Use local **main** in the canonical checkouts, then branch for new work.

| Repository | Checkout | Implementation checkpoint |
|---|---|---|
| Frontend | `/home/lu26029/dev/warpSPH` | `f3bbca40` (subsequent plan-only commits do not change implementation) |
| Core | `/home/lu26029/dev/warpSPHCore` | `02dfc28` |
| Boundaries | `/home/lu26029/dev/curvatureBoundaries` | `b87cd8e` |
| Integrators | `/home/lu26029/dev/warpSPHIntegrators` | `33df9b9` |
| Plotting | `/home/lu26029/dev/warpSPHPlotting` | `05caeb3` |
| Remote | `/home/lu26029/dev/warpSPHRemote` | `531547e` |

All checked-out active codex branch tips were already included in these integration
lines. Core main includes the precision work `c2b8aaf`. Historical dirty worktrees,
notebooks and parked experiments remain intact. No push or GPU queue is pending
from this consolidation. Inspect current status/processes before starting work.

## Next action

Implement [fast analytic-boundary integration and AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase).
Start with one existing analytic delta-SPH consumer: trace its actual geometry
backend and consumed channels, connect the qualified fast modern path, and
compare identical inputs before changing any wall closure. Complete each changed
operator's VJP and JVP before tuning or extending another consumer. The first
[polygon delta-SPH slice](docs/native_analytic_boundary_ad_2026_11_11.md) is now
implemented. The [active-contact/body-load follow-up](docs/native_analytic_impact_ad_2026_11_11.md)
also repairs input-order moving-body restart. Direct FP32 differences remain
unresolved; common-input all-FP64 reference checks pass. Qualify existing
IISPH/DFSPH consumers and closures individually before ACSPH.

The [bounded CUDA edge-group change](docs/native_edge_group_performance_2026_11_11.md)
halves the measured FP64 square-case native step cost while preserving both
precision trajectories byte for byte. CPU retains its original schedule.
Remaining analytic cost and larger-workload capacity/scaling are still open.
The [cooperative quadrature iteration](docs/native_edge_quadrature_performance_2026_11_11.md)
adds a further 22% FP64 post-impact gain (30.19→23.47 ms), with FP32 throughput
unchanged and identical trajectory bytes. FP32 preparation/launch work and
larger-workload capacity are the next bounded performance targets.

User target: FP32 execution has no FP64 operations except isolated justified
special operations using FP64 or dual-FP32 arithmetic.
User clarification, 12 November 2026: ordinary numerically stable FP32 is the
default. Paired/high-low arithmetic is an absolute exception requiring a
demonstrated need in a specific operation or exceptional regime; it is not a
blanket policy for fluid reductions or bookkeeping. FP64 is an independent
accuracy reference, not a bitwise target. Constructed cancellation/overflow
cases document limits and guard handling; neither they nor their FP64 analogues
establish workload feasibility or justify wider defaults. Judge representative
physical errors, conservation, AD consistency and cost. Reassess density, velocity diffusion
and pressure individually, preserving physical/derivative budgets, precision
guards and frozen evidence. The [ordinary 2D FP32 density reduction](docs/native_ordinary_density_2026_11_12.md)
now uses balanced additions over disjoint blocks of eight, with no high/low
arithmetic on ordinary scalar rows. Existing overflow replay remains. Production
CUDA passes 681/702 FP32/FP64 checks; installed CPU without Warp passes 662/683,
with declared skips out of 707. Independent products, replay and full restart
pass. Tank/moving controls retain guards and physical accuracy. The artificial
exact-residual requirement is retired and retained only in evidence; it is not
a feasibility criterion. Normal physical/AD budgets are unchanged. CPU density cost improves about 5–7%; no general GPU-step
gain is implied. [Velocity diffusion](docs/native_ordinary_velocity_2026_11_12.md) now also uses
ordinary FP32: 475/493 CUDA and 460/478 installed CPU passes, with declared skips
out of 495. Normal physical/AD/lifecycle controls pass, CPU operator cost falls
6–7%, and matched GPU step cost is unchanged. Artificial exact-residual cases
are not feasibility gates; guard replay remains tested. Pressure alone still
needs its separate ordinary-FP32 qualification. No paired load bookkeeping was
implemented. The
[current aggregate/hydrostatic and cache-ownership checkpoint](docs/native_fp32_aggregate_2026_11_11.md)
qualifies native nonperiodic polygon-box FP32 binding, shared rigid frames,
distance/normals and aggregate outputs. Query/support, body pose/bounds and field
controls stay live. Selected first-order primal/VJP/JVP, replay, rebuild and
complete restart gates pass: 81 CUDA / 76 installed CPU checks per precision,
five CPU skips. Higher-order/torch.func, full changing-bound aggregate capture,
broader geometry and consumers remain open. Raw-FP32 disk/box-table restrictions
are unchanged; explicit-surface/periodic/table and FP64 routes retain their policy.

Use hydrostatic balance/residual motion and moving-square density/load metrics
with matched all-FP64 and half-dt controls. Sensitive free-surface particlewise
separation stays diagnostic. Current aggregate conversion preserves those metrics;
small paired tank/moving gains are about 1–2%, not universal scaling. Casts now
fall 296→178 (converted components 495,648→134,672); actual FP64-output arithmetic
calls 268→218, counted double add/multiply/FMA thread instructions 4.28M→4.08M.
The old profiler double-input predicate includes scalar metadata; the corrected
census and its distinct hardware units are explained in the report. Native fluid
sums/topology/search account for 84.5% of remaining counted double arithmetic.
Complete FP32 remains open: normal-pressure projection, topology/contact, loads
and remaining frontend work retain explicit precision contracts. Preserve Core
precision fixes; do not cast accumulators blindly or relax guards/budgets.

Identity caches now retain keyed inputs, preventing reused tensor IDs from
causing false hits; failed ownership/profile and direct FP32 normal-pressure
difference controls are retained. Normal-pressure FP32 products pass independent
all-FP64 differences at identical rounded inputs; direct FP32 differences remain
unqualified. The [live body-bounds cache repair](docs/native_live_bounds_cache_2026_11_11.md)
now tracks box bound versions/ownership, refreshes AD tapes and local replay,
and rebuilds actual candidates correctly. It passes 90 CUDA / 83 installed CPU
checks per precision (seven CPU skips), with identical static controls and GPU
counts; no speed gain is claimed. The [FP32 no-penetration consumer](docs/native_fp32_impulse_2026_11_11.md)
now retains the impulse/pinned/load policy with 100 CUDA / 92 installed CPU
checks per precision, eight CPU skips, active prescribed/dynamic box products
and complete input/Morton restarts. Casts fall 178→176, actual FP64-output ATen
arithmetic 218→64 (remaining load bookkeeping), and counted double arithmetic
4.08M→3.65M. Controlled metrics remain close; paired final tank/moving medians
improve about 3%/5%, with explicit sample ranges. Native sums/topology/search now
account for 94.6% of counted double arithmetic. The earlier [density](docs/native_paired_density_integration_2026_11_12.md) and
[velocity](docs/native_paired_velocity_2026_11_12.md) rollouts qualified paired FP32
in their 2D owners; the density policy is now superseded above. Velocity integration passes 469/485 CUDA and 454/470
installed CPU checks in FP32/FP64, with declared skips, independent products,
replay and complete restart. Production trajectories match the research oracles;
the retained tank transient differs from the old path by only 8.5e-22 in velocity.
Counted double math falls 3.65M→3.02M→2.39M; casts and launches are unchanged.
Ordinary CSR velocity primal/VJP/JVP kernels count zero double arithmetic.
Whole GPU steps have no general speedup; one-core density/velocity operators cost
about 4–6%/6–7% more. Exceptional FP64 and other-dimension policies remain explicit.
The maintained [fluid-pressure reduction](docs/native_paired_pressure_2026_11_12.md) now
passes 674/694 CUDA and 655/675 installed CPU checks in FP32/FP64, with declared
skips. Pressure primal/VJP/JVP count zero ordinary double arithmetic; all three
reductions take the fixture total to 1.75M (52% below 3.65M). Tensor casts and
launches remain unchanged. Pressure CPU cost is +17–20%, with no general GPU-step
speedup. Four production trajectories match frozen research controls; tank FP32
has two retained transient velocity differences ≤9.1e-13 from the preceding owner.
The [two-precision pressure CUDA partition](docs/native_pressure_build_partition_2026_11_12.md)
now retains all 54 row kernels and bitwise products/physical controls. Matched
owner cold build falls 116.2→71.3 s with four jobs (1.63×), at about 20% more CPU
work and similar library size; ordinary incremental rebuild takes 73.8 s. CPU
code/cache behavior and the same 700-check scopes remain. This is not a whole-frontend
cold-build or runtime speedup claim. Next qualify ordinary FP32 pressure, then loads/topology/search. Broader build/capacity measurements remain open; preserve
guards, live controls and fixes. The rebuilt density CUDA owner still costs
351.7 s, separate from the pressure partition gain.
Earlier [preparation](docs/native_fp32_preparation_performance_2026_11_11.md),
[continuity](docs/native_fp32_continuity_2026_11_11.md),
[pressure](docs/native_fp32_pressure_2026_11_11.md),
[viscosity](docs/native_fp32_viscosity_census_2026_11_11.md),
[distance](docs/native_fp32_box_distance_2026_11_11.md) and
[rigid-frame](docs/native_fp32_rigid_frame_2026_11_11.md) reports retain frozen controls.

The runner admits analytic walls for deltaSPH, iisph, dfsph, dfsphPredictor and
dfsphShift. ACSPH and compressible consumers need integration. Short polygon delta-SPH checks repair the original I8 live-pose rejection; they
do not establish long-horizon simulation AD or physical inverse-design validity. Legacy raw-FP32 disk/box tables retain explicit accuracy limits.
Read the plan's acceptance criteria; no new default or stabilization is implied.

## Read when needed

- [ACSPH baseline and numerical caveats](ACSPH_PLAN.md).
- [Derivative scope and solve restrictions](NATIVE_MESHLESS_SOLVE_AD_PLAN.md).
- [Inverse-task blockers](NATIVE_INVERSE_VALIDATION_PLAN.md).
- [Compressible wall controls and bow-shock failure](COMPRESSIBLE_WALLS_PLAN.md).
- [Boundary library plan](../curvatureBoundaries/NATIVE_PORT_PLAN.md).

Read `CLAUDE.md` and applicable `AGENTS.md`. Python is
`/home/lu26029/miniconda3/envs/warp/bin/python`; CUDA needs execution outside the
narrow sandbox. Disposable probes start in `/tmp`; research/evidence belong in
`/home/lu26029/dev/warpSPHDevelopment/`, not maintained checkouts. Use progress,
watchdogs and VisPy/viewer output for substantial trajectories; GPU jobs serial,
performance measurements isolated. Preserve complete histories for restart tests.

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md) preserve the pre-condensation documents at frontend `f3bbca40`.
Use current plans for instructions and frozen run manifests for exact reproduction.
