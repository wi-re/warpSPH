# Analytic polygon delta-SPH integration and first-order AD

11 November 2026. Work branches: `codex/analytic-boundary-ad` in the four canonical
checkouts, based on frontend `387578f1`, boundaries `51db93a`, Core `02dfc28`
and integrators `33df9b9`. Core and integrator implementation sources are unchanged.
The user's Focus block, historical dirty worktrees and frozen I8 controls remain intact.

## Actual consumer and implementation

The existing native frontend already selects `AnalyticBoundary(box_mode='polygon')`.
The selected delta-SPH consumer therefore uses exact surface edges, not the legacy
box tables or the similarly named Warp FluxBridge function. Each fresh RHS calls
`evaluateStageWall`, binds the integrated rigid-body state, builds fixed adjacency,
evaluates native edge channels and contracts them in the world frame.

| Input/output | Actual use |
|---|---|
| Local query, support, vertices | Native edge formulas; all continuous controls enter first-order products. |
| W2/W4 nine-channel bundle | `lam`, `G`, `Cov`; hydrostatic `A(a1)` and optional `m1`/explicit-surface `m2`. |
| Cone group, gradient channels 3/4 | Surface-cover vector. |
| Auxiliary LW2/LW4 bundle | Raw `2 lambda - trace(Cov)`; the existing solver applies its physical Laplacian factor exactly once. |
| W2p5/W4p5, gradient channels 3/4 | Existing tensile shifting contribution. |
| Polygon edges and winding | Cone areas, directional extreme, signed distance/normal and final contact/shifting. |
| Body frame and field | Live translation, angle, rotation, wall velocity/acceleration and supplied pressure-gradient field. |

The edge evaluator now carries seven analytic local seeds through the same
C++/CUDA rational or stable Chebyshev formulas: query x/y, support and both
endpoints. A zero monomial coefficient can have a nonzero geometry derivative;
the derivative evaluator retains those terms. An independent collinear
extension-line control also exposed a 0.5684 transverse derivative error in the
zero-angle shortcut. Its analytic limiting derivative is now retained, reducing
that control error to 8.73e-10 without changing the principal-value primal.
Native primals keep their previous arithmetic. VJP scatters shared query/vertex loads; JVP contracts local tangents.

Fused wall and polygon contact primals remain native. Their first-order products
use Torch algebra for the existing contractions, frame transforms, chord-deficit
cone area and clipped-segment directional extreme. JVP of these small algebraic
maps currently uses reverse-over-reverse differentiation. This is a correctness
implementation, not a fused derivative performance claim. No numerical finite
difference, Warp fallback or detached continuous control implements the products.

Discrete membership, winding, wrapping, rank, extrema and pressure/contact switches
use their selected branch. Integer neighbour counting now admits live inputs;
its output remains an integer control. Other utility diagnostics retain their
existing derivative guards. Tensor angles stay attached in rigid-frame accessors.

Stage and kinematics caches do not cross AD-tape lifetimes or bake warm eager
values into capture. The stage cache also tracks support, forcing and consumed
configuration. Eager surface vertex/topology changes invalidate acceleration and
broadphase caches. Geometry changes require index warm-up and graph recapture;
query/support/rigid-pose replay uses the existing bounded device index.

## Qualification and exact limits

Evidence and retained research:

- [Run evidence](../../warpSPHDevelopment/core/experiments/analytic-boundary-ad/2026-11-11-r1/).
- [Research probes](../../warpSPHDevelopment/core/research/native-backend/experiments/analytic_boundary_ad_20261111/).

Independent directional differences exercise each query/support/vertex/pose/field
control, with separate weighted transpose products. Native primals with AD enabled
match the corresponding non-live path bitwise. Frozen original-main versus
changed-stack four-step CPU controls match all 22 retained particle/history/body
fields bitwise in both FP32 and FP64. FP32 uses stable edge plans;
matched all-FP64 controls retain rational and stable plans. On the initial CPU
FP64 two-step production trajectory, the combined directional error was at most
1.36e-9, with transpose products 0.004031300443459462 and 0.004031300443459461.
These are short selected-branch checks, not long-horizon inverse validation.
The tiny tank trajectory has no active penetration correction; nontrivial cone
and directional-contact products are qualified separately at common inputs.

The real delta-SPH fixture preserves two fresh RHS evaluations, default wall
closures, detector, shifting and finalization. It independently varies rigid
translation/angle, nonuniform fluid positions, state supports and wall vertices
through the production provider. The scheme's
initial nominal closure length, physical coefficients, timestep and topology
policies remain fixed controls; initialisation/support-policy differentiation is
not inferred from state-support products. The four-step versus complete 2+2
restart checks all particle tensors, numerical histories, delta-stage masks and
body state, including loads. The repeated tiny numerical loops omit video and
stream step/time/cost; no substantial physical trajectory is claimed here.

The new FP32 trajectory screen initially failed at difference step 1e-3: three
position components exceeded the unchanged error bound (maximum 5.20e-5).
A retained five-step-size sweep identifies rounding growth below 3e-3; 1e-2 passes
the same bound. No tolerance or guard was widened. This does not establish an
arbitrarily small FP32 directional-difference limit.

The explicit raw FP32 monomial route failed an independent edge derivative screen
(query-control error 0.0073063 against a 0.002 budget; support-control error
0.0087929). Automatic AD now rejects that
route; its primal diagnostic remains available. Legacy raw-FP32 full-channel
box/disk table restrictions are unchanged. Conditioned triangle, disk-table,
general solid and other geometry derivative contracts are not expanded by this
polygon qualification. Forward products use `torch.autograd.forward_ad`; `torch.func` transforms are
not registered. Higher derivatives, exact vertex/tangency/tie limits, derivatives
across branch/topology changes and long sensitive objectives remain
unsupported/unqualified. Live Scene shape inputs use the tensor-preserving
`SurfaceRep(vertices, edges, conditioned=False)` constructor; `polygon(...)`
remains a static host construction helper.

Launch rejection, fresh-process import freedom and physical installation without
Warp are separate gates. The isolated four-wheel CPU source/JIT installation
uses ordinary offline dependency resolution and `pip check`, verifies Warp package
and metadata absence, checks wheel payload bytes and installed module origins,
and runs the product/trajectory/restart fixtures. First use still needs a native
compiler/Ninja and, for CUDA, the matching toolkit. Cold build times and correctness
run times are not throughput measurements.

| Final gate | Result |
|---|---|
| Polygon product suite, source CPU | 12 passed, 1 CUDA skip in each precision |
| Polygon product suite, source CUDA | 13 passed in each precision, including changed-input graph replay |
| Real delta-SPH products, complete restart and cache fixture | 3 passed on CPU and CUDA, each precision |
| Isolated installed CPU stack, Warp package/metadata absent | 15 passed, 1 CUDA skip in each precision; wheel payloads and installed origins verified |
| Boundary products with Warp launches rejected | 12 passed, 1 CUDA skip |
| Existing edge primal/reference regression, final source | 23 passed, 1 CUDA skip, FP64 |

The CUDA trajectory qualification explicitly loads a complete current-source Core
library and a focused current-source frontend library, with dispatched operators
and library hashes retained. It omits eight unrelated compressible families from
the frontend link after the broad build was stopped; no missing operator fallback
is used. This qualifies the exercised delta-SPH path, not a completed full frontend
CUDA build. The source/JIT four-wheel CPU installation uses the ordinary full
frontend build.

## General build cost

The user requested investigation of full build time. The broad CUDA invocation
was stopped at 1756.77 seconds after Core completed; the full frontend duration is
unknown. The subsequent focused incremental build reused completed objects and
took 537.079 seconds. These are correctness-run observations, not comparable cold
build measurements. Frontend discovery includes 60 CPU and 60 CUDA manifest
sources, including families unused by delta-SPH. Individual completed CUDA tasks
cost hundreds of seconds (Core Laplacian 405.873; frontend compatible products
521.118). Compiler tasks overlap, so their durations must not be summed as elapsed
time. Flags and arithmetic are unchanged.

The [build-cost evidence](../../warpSPHDevelopment/core/experiments/analytic-boundary-ad/2026-11-11-r1/build-cost/README.md)
retains raw Ninja logs, source inventories and per-file timings. The existing
[performance plan](../PERFORMANCE_SCALING_PLAN.md#native-build-cost) now owns
cold/incremental/cache-hit/prebuilt controls, dependency scope, template/compiler
phase cost and cache invalidation. No loading/build-policy change or speedup claim
is adopted in this implementation slice.

## Next dependency

The [active-impact/contact and body-load follow-up](native_analytic_impact_ad_2026_11_11.md)
adds moving/dynamic controls and repairs input-order moving-body restart. Its
direct FP32 difference limitation remains explicit. Next qualify other existing
analytic consumers and their pressure/BC variants before
extending ACSPH. Preserve its restored source-count/history particle-wall control.
ACSPH spatial/history coupling, compressible support/EOS/momentum/energy closures,
physical energy/work accounting and I8/I9 long-gradient issues remain separate
requirements. No default, force, filter, stopping tolerance or stabilizing operator
was changed. The formulas are the existing edge-reduction derivation,
`scene/fused.py`, native `wall.h`/`contact.h`, and the solver's documented mirror,
hydrostatic and shifting closures; no new wall model was introduced.
