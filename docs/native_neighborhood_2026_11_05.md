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
capturable device fill. No solver tolerance or physical setting is changed.

Chunk checkpoint recipes now retain the search producer (version 2); version-1
recipes remain readable. Flat driven-flow history and legacy chunk import also
retain the producer, while older files keep their original Warp interpretation.
Restoration still recounts and verifies topology before installation. Test row
hashes canonicalize ID widths while preserving the exact ordered ID values;
storage-width changes cannot masquerade as changed neighbors. The allocation
recovery fixture now intercepts the actual shared stage owner.

## Qualification and the retained IISPH failure

New core lifecycle tests pass on CPU and CUDA, rejecting every Warp launch in
the native calls. Independent minimum-image membership covers Gather, Scatter
and SuperSymmetric supports, reuse, filtering, four bounded chunks and checkpoint
repartitioning. Fixed-grid outputs match the existing Warp keys/tables exactly,
including uint32 hash overflow; CUDA nested capture/replay passes. Existing Warp
search/grid/checkpoint checks pass 223 cases (one skip), and native-runtime
Verlet/chunk checks pass eight cases.

The frontend's explicit-native periodic delta, delta+ and plain DFSPH controls
pass on CPU and CUDA: exact flat/chunk accepted fields, changed-chunk restart,
and a guard rejecting all Warp launches in each RHS. The native delta+ whole-step
graph also captures and runs. Existing default-search configuration, graph,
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
Final measured ratios will be recorded after the frozen-source sweep completes.

Research source: external
`core/research/native-backend/experiments/frontend-operators/native-neighborhood-20261105/`.
Raw evidence: `core/experiments/native-neighborhood-20261105/`, including source
and library receipts, failed development controls and matched timing outputs.
