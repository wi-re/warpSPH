# Native CompSPH AD stabilization — 9 November 2026

The five CPU FP32 failures identified in the [merge audit](native_compsph_ad_merge_audit_2026_11_09.md)
are repaired at the existing tolerances. Three additional inherited CUDA FP32
force-product failures remain explicit merge gates. This checkpoint is not a
claim that the combined repositories are ready to merge.

## Retained repair

CPU FP32 force reverse products accumulate trace cotangents in an external FP64
array, then convert each input contribution back to the tensor precision. Trace
values, local Jacobians, default replay and CUDA force arithmetic are unchanged.
The Core host-only replay overload has a standalone cancellation regression.
FP64 force products and all force primal/JVP paths retain their existing code.

For FP32 standalone heating products with inferred volume and a density-independent
viscosity signal, differentiate the equivalent mass-based expression. In this
case `V_j*rho_j = m_j` and `V_j*Pi_i = m_j*signal/rho_i`; the reference-density
sensitivity is exactly zero. Retain the literal primal value. Explicit-volume
inputs retain their independent density sensitivity. Unsupported viscosity terms,
nonpositive geometry/density and nonfinite intermediate states replay the original
expression. Regression checks cover reverse/forward products, explicit volume and
singular categories. No numerical settings, defaults or tolerances changed.

Broader trace-template, quotient and predictor-algebra experiments were rejected:
their CUDA controls exposed additional failures. Only the host replay overload
and the bounded heating cancellation repair are retained. This was correctness
work; no performance claim is made.

## Final qualification

Fresh final caches: `compsph-stabilization-full-r7-cpu`,
`compsph-stabilization-r7-cuda` and isolated installed `extensions-r7`.
CPU uses the normal complete frontend/Core build manifests. CUDA rebuilds the
affected force/heating sources and validation against the unchanged qualified
Core runtime; it is a focused owner build, not a new cold full-stack CUDA build.

| Selection | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| CPU FP32 force/heating/work/operators | 863 | 52 | 0 |
| CPU FP64 force/heating/work/operators | 899 | 16 | 0 |
| CUDA FP32 force/heating | 541 | 26 | 3 inherited |
| CUDA FP64 force/heating | 568 | 2 | 0 |
| Core CPU default AD selection | 40 | 386 deselected | 0 |
| Standalone C++ checks | 6 | 0 | 0 |
| Installed without Warp, CPU, each precision | 8 | 0 | 0 |
| Installed without Warp, CUDA, each precision | 6 | 2 CPU-only | 0 |

Installed CPU checks use newly built wheels and ordinary JIT construction of
complete installed libraries. Installed CUDA checks load the freshly qualified
focused owner library explicitly. The isolated environment has no Warp package,
rejects attempted Warp imports and verifies both package origins inside the
environment; offline installation and dependency checks pass. These owner checks
do not replace the earlier N3 complete-run installation qualification.

Old/new primal comparisons are bitwise identical for 1,350 output tensors per
device/precision: 5,400 tensors total across CPU/CUDA FP32/FP64, 1D–3D, 15 viscosity
terms and six correction profiles for force/heating. Normalized device source
comparison also confirms that the default force trace and replay token streams
are unchanged. These checks apply to this AD-only checkpoint; a geometry repair
may legitimately change FP32 primal results.

Reproduction selections:

```sh
python -m pytest tests/test_nativeCompForceAD.py tests/test_nativeCompHeatingAD.py tests/test_nativeCompWorkAD.py tests/test_nativeCompOperators.py -q
python -m pytest tests/native/torch/test_autograd.py -m 'not extended' --device cpu -q
ctest --test-dir /tmp/compsph-stabilization-standalone-r1 --output-on-failure
```

The evidence receipt records complete environments, source/library hashes,
commands, wheels, exact selections and rejected controls.

## Remaining CUDA gate

The final pre-repair N3 installed CUDA libraries reproduce the same three failing
cases with exactly the same offending components and reported discrepancies as
the final repair. They are not suppressed or converted to expected failures.

| Force profile | Product | Failing comparison | Absolute discrepancy |
| --- | --- | --- | ---: |
| DeltaSPH viscosity, raw, 3D | query position [2,1] | native/Warp | 1.8119812e-4 |
| DeltaSPH viscosity, renorm, 3D | query position [2,1] | native/independent FP64 | 2.5629997e-4 |
| MonaghanGingold1983, CRK, 2D | query position [5,0] | native/independent FP64 | 6.4086914e-4 |

Here DeltaSPH names the viscosity option inside CompSPH, not the delta-SPH solver.
A further control evaluates both independent precisions at identical stored
inputs. For raw DeltaSPH, the all-ones component is Warp `0.3045501708984375`,
native FP32 `0.3047313690185547`, and independent FP64 `0.30487108134059326`;
native FP64 agrees with the latter to 1.3e-11. The Warp and independent FP64
acceptance intervals at `atol=rtol=4e-5` are disjoint. A native-only arithmetic
change cannot satisfy both current reference requirements for that component.
This is a concrete reference-accuracy blocker requiring coordinated investigation.
Weighted products and the complete FP64 suite pass; that does not waive FP32.

## Integration order

Checkpoint this repair separately, then integrate the stable periodic-distance
work before final merge qualification. The source worktree is
`/home/lu26029/.codex/worktrees/stable-periodic-distance/warpSPHCore`, branch
`codex/stable-periodic-distance`; its uncommitted changes were inspected and
frozen read-only, not committed, moved or modified here. Its base is older than
the native branch, which already contains an earlier close-pair distance repair.
Reconcile the implementations rather than replacing newer files wholesale.
Preserve native import guards when combining the tensor helpers.

That work adds large-image arithmetic, search-preparation preservation and a
negative control for a lost in-support pair. Its own plan leaves native CUDA,
evolving consumers and frontend integration outstanding. Qualify those before
merging: direct/prepared displacement, cutoff membership, seams/half-box policy,
AD away from ties, rebuild/checkpoint and short matched periodic trajectories.
Recheck the three CUDA discrepancies; no evidence yet attributes them to the new
geometry fix. Keep launch rejection, source import rejection and real installed
execution without Warp as separate integration gates. Preserve historical
numerical baselines and the inherited standard-checkpoint xfail.

Core repair commit: `348fcbf`; frontend entry `723b261`; boundaries `5ac7bf1`.
Evidence: `frontend-compsph-ad-stabilization-20261109-r1` under the external core
experiments root. No merge, push, simulation or timing campaign was performed.
