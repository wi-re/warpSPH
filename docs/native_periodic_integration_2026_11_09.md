# Stable periodic geometry integration — 9 November 2026

Core `e16abb4` and the paired `codex/native-periodic-integration` frontend branch
reconcile the uncommitted stable-periodic-distance work with the newer native
runtime, FP32 determinant repair and existing operator contracts. The original
`codex/stable-periodic-distance` worktree is preserved; no main-branch merge or
performance work has been performed. CPU and CUDA qualification are complete for the declared geometry/runtime
matrix; the inherited AD discrepancies remain separate merge-readiness issues.

## Changes and observed blockers

Shared tensor/Warp/native displacement helpers preserve nearby stored coordinate
bits and use separate coordinate remainders for nonlocal pairs. Direct/prepared
native traversal uses the same image rule. Tensor search preparation, fixed-grid
slots and Verlet motion retain in-domain coordinates. Frontend position updates,
meshless/DFSPH wrapping and coverage renewal use the shared tensor helpers.
The meshless position update retains its existing bound products; this does not
add meshless or solve-level AD. Existing half-box, norm-floor, rank, neighbor,
tolerance and backend-default policies remain in force. Round-based reconstruction
and calibration helpers retain their existing tie policy.

The first full installed build found a CRK derivative caller of the removed
`minimum_image_delta` helper. It now evaluates the stable two-coordinate helper,
then preserves the existing fixed-image winding products.

The next operator check found 24 wrapped-bound AD failures across consumers:
`wp.mod` preserves the new primal geometry but omits its period derivative.
Explicit Warp pullbacks restore the fixed-image rule. Away from image ties,
`dx=x-y-n*(upper-lower)` has position derivatives `(+1,-1)` and bound derivatives
`(+n,-n)`. Local pairs do not touch bound adjoints, even with NaN output
cotangents. This repairs a shared reference derivative; no native primal or
floating-point tolerance was changed to hide the failures. The pre-repair XML
retains all 24 failures.

## CPU evidence

| Gate | Result |
| --- | --- |
| Tensor exact-rational/local-bit/derivative tests | 11 passed |
| Warp geometry/search/motion, each precision | 36 passed, 13 skipped |
| Native cutoff and three-runtime grid-layout checks | 4 passed |
| Standalone native CPU, expanded spans | 7 passed |
| Frontend geometry with all Warp imports rejected | 26 passed |
| Native periodic coverage renewal | 3 passed |
| Force/heating/periodic-AD/borrowed-grid owners, FP32 | 645 passed, 34 skipped |
| Same owner selection, FP64 | 669 passed, 10 skipped |
| Complete source runs with Warp launches rejected, each precision | 4 passed |
| Cold isolated installed native matrix, each precision | 49 passed, 2 skipped |
| Final-wheel isolated installed matrix, each precision | 49 passed, 2 skipped |

The source launch gate includes 2D CompSPH/CRKSPH, a 3D MFM trajectory and a
fixed-support grid trajectory. The larger installed matrix covers complete
setup, periodic 2D/3D schemes, sampled/modern analytic walls, search/rebuild,
accepted steps, graphs where supported, restart and final H5 output. These tiny
regression loops intentionally omit video and stream progress; no campaign was
started. Installed Scene components also pass at both CPU precisions.

Launch rejection in a Warp-runtime process, source import rejection and actual
installation/execution without the Warp package are separate evidence gates.
Do not infer them from quiet timesteps. Existing deferred ACSPH/dynGPUSPH,
meshless/solve-AD and legacy full-table scopes remain unchanged.

## CUDA evidence

The combined force/heating/periodic-AD/borrowed-grid matrix has 650 passes,
26 skips and the same three exact inherited failures in FP32; FP64 has 677
passes and two skips. The raw-11, crk-1 and renorm-11 components retain their
pre-integration discrepancies of 1.811981201171875e-4, 6.40869140625e-4 and
2.562999725341797e-4. No tolerance or failure policy was changed.

Both precisions pass 49 Warp geometry/search/motion checks, including the repaired
box-bound products. All ten standalone native CPU/CUDA checks pass; a separate
expanded direct/prepared GPU executable covers non-unit spans and large images.
Native cutoff checks pass both dtypes. Source launch rejection passes four
complete runs per precision; source import rejection passes 26 geometry tests.
Final-wheel installed CUDA execution passes 49 checks/one skip/one strict
inherited checkpoint xfail in FP32, and 50 checks/one skip in FP64.
The cold installed CUDA matrix has the same results, with both Scene precisions
also passing.

A broader 99-test follow-up selection found four CPU FP32 Inutsuka reference
VJP mismatches (77 passes, 18 skips); FP64 has 81 passes and 18 skips. All four
reproduce with identical failure messages in the pre-distance checkpoint,
the frozen distance libraries and the isolated range-repair candidates.
They are additional inherited merge-readiness findings, not attributed to the
distance or range repairs. In the sampled order-1 reference-position component,
native FP32 gives 1.6217231750, Warp FP32 1.6218528748 and native FP64 1.6216776344;
a central FP64 primal difference gives 1.6216755228. The strict Warp comparison
remains failed; baseline reproduction does not waive it. The full mathematical
AD diagnosis belongs to the follow-up queue.

## Build and package provenance

Cold source/native-JIT installs own fresh CPU/CUDA caches under
`/tmp/native-periodic-installed-{cpu,cuda}-r2`. The initial r1 install attempts
retain the CRK build failure. The later custom Warp pullbacks are not imported by
the native runtime. Final wheels in `/tmp/native-periodic-final-installed-r1`
include those pullbacks and the final meshless position derivative preservation.
The final prefix was populated through the ordinary offline resolver and passes
pip check, with explicitly resolved dependency links and no Warp distribution,
editable installs, source PYTHONPATH or system site-packages. Native package
origins are checked inside that prefix and all attempted Warp imports rejected.

All native source/header files of the final wheels are byte-identical to the
cold-qualified build inputs (222 Core and 212 frontend files checked). Final
wheel execution loads those exact freshly compiled libraries explicitly; it is
a final-package/warm-library check alongside the separate cold native-JIT gate.
It is not represented as another cold compilation. Generator/Scene qualification
belongs to the cold installed gate, with unchanged boundary sources.

A final-prefix preflight initially omitted the Ninja tool path and another guard
preflight rejected the validator's own package-absence query. Their logs remain
separate; the corrected gate uses the established toolchain and the maintained
validator's guard. CPU post-pullback text logs accidentally reused the initial
r1 names; the completed text logs were renamed r2. Original failing r1 XML,
including all 24 failure messages, is preserved. No earlier immutable receipt
was overwritten.

## Scope and next work

CUDA direct/prepared geometry, Warp bound products/search, complete installed
runs, source launch/import gates and the owner matrix are now recorded above.
All GPU work used the shared lock; no performance campaign was run. The three
inherited CompSPH CUDA discrepancies are exactly unchanged. The source branch's
large-image pair oracle is distinct from any grid-index range limitations; this
increment does not claim unlimited image counts in every search representation.

Continue the confirmed FP32 quotient,
acoustic-Riemann and spectrum-scaling queue from the
[stability screen](native_fp32_stability_screen_2026_11_09.md). Preserve deliberate
reference-replay policies rather than rewriting every division or reduction.

CPU receipt: `frontend-native-periodic-integration-cpu-20261109-r1`, finalized and verified once. Frontend CPU checkpoint `2737857`.

CUDA receipt: `frontend-native-periodic-integration-cuda-20261109-r1`; the finalizer is single-use. CPU receipt remains unchanged.

Immutable CUDA receipt finalized and SHA-verified (772 files); never rerun `/tmp/finalize-native-periodic-cuda-r1.py`.
