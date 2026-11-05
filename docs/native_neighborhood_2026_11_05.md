# Native neighborhood integration — 5 November 2026

The frontend can now select core's native neighborhood lifecycle without
changing its Warp-runtime particle types. Set `neighborBackend='native'` in a
run's simulation options, or `config.compute.neighborBackend='native'` for a
low-level call. `warp` is independent of numerical-operator selection; `auto`
follows the selected core operators. The default, None, preserves existing
module choices: SPH's Warp search and meshless's existing geometry-owned search.

This reuses core's C++ CPU/CUDA compact index, CSR search, Verlet validity and
filtering, and bounded whole-row chunk collection. Public core lifecycle calls
accept a per-call `backend`; returned adjacency records its producer so later
validity/filter calls and restarts inherit it. Switching producer forces a
rebuild rather than silently reusing a different search policy. Native neighbor
rows are canonical ascending reference IDs; particle and CSR row order stay in
input order. Numerical accumulation can consequently differ from Warp traversal.

## Storage, graphs and restart

Chunk planning and owned allocation remain bounded. References stay global;
there is no intermediate concatenated J/work buffer. Native flat search keeps
wide IDs/offsets, int64 scans and pointer arithmetic. Bounded chunks retain their
configured ID/offset widths and conservative capacity policy. This does not add
an int32-versus-int64 tuning policy or remove the fixed grid's intrinsic int32
cell-coordinate/table and int64 linear-key requirements.

Fixed-shape support grids reuse the existing Torch-owned slots/build structure;
their integer indexing and unsigned-wrap hashing now have templated native
CPU/CUDA/HIP kernels in core's module-owned index translation unit. GPU launches
use the current Torch stream and grid-stride launcher. Existing support and pair
physics are reused. Native variable-size list construction stays outside graph
capture; fixed-adjacency validity checks and fixed-grid builds are capturable.
A scalar Verlet-scale upload discovered during qualification is replaced by a
capturable device fill. In-place rebuilds retain compatible validity snapshot
addresses; replacing these snapshots had caused unnecessary whole-step graph
recaptures. The repaired CompSPH and CRK controls each match 120 eager steps
exactly, with the existing replay and CompSPH recapture limits intact.

Native flat CSR fills final COO storage directly and initializes only unused
capacity. Foreign narrow buffers are rejected for reuse rather than silently
narrowing wide IDs or offsets. CPU row fills are serial within each row; GPU
integer row writes use core's existing 32-lane cooperative launcher. This changes
no floating-point reduction. An intermediate serial GPU fill regressed badly and
is retained as failed performance evidence. No solver tolerance or physical
setting is changed.

Chunk checkpoint recipes now retain the search producer (version 2); version-1
recipes remain readable. Flat driven-flow history and legacy chunk import also
retain the producer, while older files keep their original Warp interpretation.
Restoration still recounts and verifies topology before installation. Test row
hashes canonicalize ID widths while preserving the exact ordered ID values;
storage-width changes cannot masquerade as changed neighbors. The allocation
recovery fixture now intercepts the actual shared stage owner.

## Qualification and the retained IISPH failure

The 18 new core lifecycle checks pass across CPU and CUDA, rejecting every Warp launch in
the native calls. Independent minimum-image membership covers Gather, Scatter
and SuperSymmetric supports, reuse, filtering, four bounded chunks and checkpoint
repartitioning. Fixed-grid outputs match the existing Warp keys/tables exactly,
including uint32 hash overflow; CUDA nested capture/replay passes. Wide global
row IDs above INT32_MAX, narrow-output overflow rejection, foreign-capacity
reuse and snapshot-address retention have focused regressions. Existing Warp
search/grid/checkpoint checks pass 223 cases (one skip), and native-runtime
Verlet/chunk checks pass eight cases.

The frontend's explicit-native periodic delta, delta+ and plain DFSPH controls
pass on CPU and CUDA: exact flat/chunk accepted fields, changed-chunk restart,
and a guard rejecting all Warp launches in each RHS. The native delta+ whole-step
graph captures and matches the eager accepted fields exactly. Existing default-search configuration, graph,
delta/projection and restart selection passes 70 cases, excluding unsupported
native derivative requests. Focused legacy import and coordinated neighbor
allocation-recovery checks pass. Changed HIP gfx942 GPU compilation passes;
AMD execution and ROCm host/wheel linkage remain untested.

The small default IISPH relaxation stress is not qualified for native search.
Its first identical-input solve has the same 4,070 neighbors and identical
divergent residual history with Warp-order, native-order and sorted-Warp CSR.
The measured Jacobi iteration spectral radius is about 1.79; after 100 iterations
the reported residual is about 1.93e22. Relaxation subsequently drives positions
to about 1e22 before the native-search run becomes nonfinite. Original Warp search
lets this stress finish; that completion does not validate its initialization.
This is retained separately from backend implementation checks. No damping,
pressure target or test tolerance is changed to hide the failure, and native
neighborhood selection is not made an unconditional default.

The initial broad development selection also included explicitly unsupported
native AD requests and exposed stale allocation-injection/ID-width test helpers.
Its interrupted log and all failed controls remain retained. Passing selections
are narrower and separately recorded; they do not qualify every scene or AD mode.

## Performance evidence

Matched neighborhood-only measurements use the core setup: fixed native
numerical operators, identical Warp-prepared initial fields, then explicit
Warp/native neighborhood selection before five untimed warmup steps. Timed
accepted-step intervals, isolated completed public search calls and exclusive
stage/dispatch profiles run separately. CPU uses one pinned thread with 4,096
particles; CUDA uses four pinned host threads with 65,536 particles. CSR and
1/2/4 chunks use identical TGV physical policies, dt=1e-4 and n_h=4; sound speed
is 10 for delta methods, and Sun shifting is active. Compilation is excluded.
The final matched CSR ratios are:

| Method | CPU completed step | CUDA completed step | CPU fresh build | CUDA fresh build |
| --- | ---: | ---: | ---: | ---: |
| deltaSPH | 1.088× | 1.010× | 0.986× | 2.341× |
| Sun delta+ | 1.097× | 1.043× | 0.983× | 2.338× |
| Plain DFSPH | 1.056× | 1.005× | 0.999× | 2.278× |

Each ratio is Warp-search time divided by native-search time at the **same
layout**, with native numerical operators on both sides. This is not an all-Warp
versus all-native solver comparison. Near-unity CUDA step ratios should not be
read as a robust large win. The native CPU CSR rebuild remains up to 1.7% slower;
the failed performance result is retained rather than hidden. The short step
windows have no topology rebuilds and cannot predict rebuild-heavy scene speed.

Original unchanged 1/2/4-chunk controls show 1.015–1.045× CPU and
1.023–1.109× CUDA completed-step ratios. Their complete public builds show
about 1.17–1.19× CPU and 1.41–1.74× CUDA speedups. These chunk cells retain
core `0016191`; final CSR uses `77dd7a9`. The final allocation/row-fill changes
are inactive in the measured `storeI=False` chunk route. Frontend numerical and
integration source is `52d667c` throughout. Exact source archives and library
hashes are retained, including the new cooperative GPU library.

All 24 native-search stage cells report zero Warp launches. A separate complete
CUDA CSR-build trace confirms the cooperative native integer filler and native
search kernels, with no Warp kernel names. Final kinetic-energy differences
between the two search routes stay below 0.00001% in these short controls; this
is not a long-time scene-accuracy or energy-conservation claim.

Final validation checks matched IC fields, physical configuration, accepted
clocks and input particle order across both searches. DFSPH's t0 observer is
before the existing one-time projection mass calibration: final masses match
the declared lattice factor exactly on both searches; this is not mass drift.
The final CSR allocation/row-fill repair leaves all native endpoint fields
bitwise unchanged from the original native-search control. This exact repair
regression is separate from accepting ordinary backend roundoff differences.

Two unrelated ACSPH jobs started during one final measurement attempt. Those
samples and the interrupted queue are retained as contaminated evidence. The
qualified final CSR campaign waits for the other GPU compute processes to exit;
no unrelated job was stopped. The serial GPU row-fill regression, first graph
recapture failure, initial mass-observer analysis failure and all superseded
runs remain available.

Final plots and tables live in external evidence `analysis-final/`: the heatmap
contains all 24 CPU/CUDA method/layout cells, while the stage figure follows
core's exclusive aspect/engine visualization. Its instrumented costs are not
substituted for the separately measured uninstrumented completed-step ratios.

Research source: external
`core/research/native-backend/experiments/frontend-operators/native-neighborhood-20261105/`.
Raw evidence: `core/experiments/native-neighborhood-20261105/`, including source
and library receipts, failed development controls and matched timing outputs.
