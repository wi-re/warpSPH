# Gamma JVP and reverse backprop: qualified comparison

10 November 2026. Follow-up to [practical inverse validation](native_inverse_validation_2026_11_10.md).
Four matched CUDA optimizations complete **200 updates each**. Forward JVP and
reverse backprop follow the same optimization path within rounding error. The
choice changes memory and compute; it does not improve the gradient or intrinsic
Adam convergence here. A separate scalar Gauss–Newton use of the residual JVP
column reaches the FP64 target in five accepted updates.

## Problem and derivative contract

Actual public CompSPH RHS and package RK2, 1600 particles, 400 fixed steps,
`dt=.000075` (time .03), periodic mirrored Sod, B7, NoScheme supports and expanded
pairs for derivatives and controls. Each evaluation resets native search state;
real CSR build/reuse and evolving continuous geometry remain in the trajectory.
Initial positions, masses and specific internal energies are fixed when gamma
changes. Target is direct rounded 5/3; gamma starts at 1.95. This is a constrained,
noiseless synthetic identification task with the other model inputs known.

For `z[n+1]=F(z[n],gamma)`, forward sensitivity propagates
`s[n+1]=F_z s[n]+F_gamma`, with zero initial sensitivity here. Reverse discrete
adjoints propagate loss cotangents with `F_z.T` and accumulate `F_gamma.T` products.
Both differentiate the same finite trajectory. There is no additional adjoint
linear solve in this explicit case. Neither a separate continuous adjoint nor the
Core converged-root implicit solve rule is used.

Classic Torch forward AD runs under `no_grad()`, streaming the tangent without a
reverse history graph. Reverse uses `autograd.grad`. Both include
`gamma(theta)=1.1+1.1 sigmoid(theta)` and its chain rule. Neighbor membership,
rebuild decisions, selected compression/floor branches and timestep controls are
discrete; continuous positions, density, volumes, geometry and EOS remain live.
Prescribed dt and NoScheme avoid differentiating adaptive timestep/support policy.
This does not qualify arbitrary switching surfaces, walls, retries or other schemes.

## Controlled convergence

Same independent Adam states and schedule: .08 for 100 updates, .02 for 50,
.005 for 50. Loss is normalized terminal velocity MSE. Best selection is among
200 **pre-update training evaluations**; the final candidate after 200 updates is
also evaluated and reported separately. Held-out loss uses the selected best at
800 steps (time .06). An update cap does not certify an optimum or a residual root.

| Precision | Method | Best in first 70 evaluations | Selected best of 200 | Selected gamma | Held-out 800 loss | Final after 200 loss |
|---|---|---:|---:|---:|---:|---:|
| float32 | reverse | 4.325772e-08 | 1.098258e-09 | 1.666666746139526 | 1.457397e-08 | 2.390678e-09 |
| float32 | jvp | 4.431175e-08 | 1.098258e-09 | 1.666666746139526 | 1.457397e-08 | 2.390678e-09 |
| float64 | reverse | 3.446624e-08 | 2.422835e-14 | 1.666666734151749 | 4.094137e-14 | 3.213587e-11 |
| float64 | jvp | 3.446624e-08 | 2.422834e-14 | 1.666666734151749 | 4.094137e-14 | 3.213587e-11 |

Final gamma is 1.6666643619537354 in FP32 and 1.6666642089024557 in FP64 for both
methods. The paired initial 18 tensor fields and target velocities are bitwise
identical. FP32 best and final terminal velocity arrays are bitwise identical
between modes; its maximum gamma difference anywhere in the update histories is
4.7684e-7. FP64 selected gamma differs by one double ULP; the loss curves overlap
within rounding. Neither method has a material optimizer-convergence advantage.

Going beyond 70 helps: selected loss improves about 39–40x in FP32 and 1.42 million
in FP64. The learning-rate schedule also changes after update 100, equally for both
methods; do not attribute that improvement to AD mode. Adam is nonmonotone and the
final iterate can be worse than an earlier selected best.

The new FP32 target is direct rounded 5/3. The older 70-update harness generated
truth through bounded theta, rounding to the adjacent FP32 gamma. Comparisons
above use the first 70 and all 200 evaluations **within these same new runs**.

## Compute and memory

Warmed medians of three repeats after one warmup; real search, integration and
products. CPU uses one Torch/BLAS thread. Times exclude video/viewer overhead.
Reverse time includes its forward pass and backward sweep; JVP time is the full
primal+tangent sweep. These are single-parameter costs, not full IC Jacobians.

| Device / condition | Precision | Primal seconds | Reverse total seconds | JVP total seconds |
|---|---|---:|---:|---:|
| CPU, one thread | FP32 | 2.371 | 24.287 | 14.911 |
| CPU, one thread | FP64 | 3.238 | 26.737 | 19.222 |
| CUDA, observed co-run | FP32 | 1.895 | 4.784 | 5.267 |
| CUDA, observed co-run | FP64 | 1.891 | 6.549 | 6.135 |

CPU JVP is 1.63x / 1.39x faster here. Under the recorded CUDA co-run conditions,
FP32 JVP is about 10% slower and FP64 about 6% faster. An active compute peer was
observed in both repeated GPU blocks (six/seven occupancy samples). These are
**not idle-device rankings**. Earlier changing peer load gave reverse 3.15–12.17s,
JVP 3.25–13.05s and primal 1.07–7.72s. The apparent FP32 training-time advantage
(1697.44s reverse versus 893.46s JVP cumulative evaluations) is confounded by that
changing load; it is not an AD speed ratio. The repeated blocks are steadier, with
warmed maximum/minimum ratios at most 1.055. Raw ranges and per-process SM samples
remain in the receipt. No peer was stopped or messaged.

Additional GPU peak **Torch allocation above the live baseline**, decimal MB:

| Precision / horizon | Reverse MB | JVP MB |
|---|---:|---:|
| FP32, 50 steps | 42.819 | 3.148 |
| FP32, 400 steps | 335.689 | 3.148 |
| FP32, 800 steps | 670.397 | 3.148 |
| FP64, 400 steps | 623.851 | 5.330 |

JVP avoids storing the reverse time history. The 400-step incremental-allocation
ratios are about 107x / 117x; these are **not total process-memory ratios**.
Context, library, allocator reserve and baseline state memory are separate.
CPU process peak RSS is cumulative and is not compared to GPU incremental bytes.
For many independent initial-condition unknowns, one JVP per direction changes
the compute tradeoff; this one-gamma result is not a universal JVP recommendation.

## Full residual column: a more useful optimizer

A separate scalar Gauss–Newton trial uses the full velocity residual JVP column:
`step=-dot(residual,j)/dot(j,j)`, theta step cap .5, Armijo coefficient 1e-4,
at most 12 trials/iterations, strict normalized-loss target 1e-14. This uses only
first-order products; it is a different optimizer from the matched Adam runs.
All four make five accepted updates with six JVP evaluations:

| Device / precision | Gamma | Train loss | Held-out loss | Total seconds | Strict stopping result |
|---|---:|---:|---:|---:|---|
| cpu float32 | 1.666666150093079 | 1.84324e-09 | 1.68924e-08 | 146.51 | Line search stalled |
| cpu float64 | 1.666666666663662 | 4.803763e-23 | 8.076748e-23 | 147.02 | Target met |
| cuda float32 | 1.666666746139526 | 1.098258e-09 | 1.457397e-08 | 73.47 | Line search stalled |
| cuda float64 | 1.666666666663662 | 4.804266e-23 | 8.072776e-23 | 53.11 | Target met |

Total includes line-search trials and held-out validation, excludes initial target
construction. GPU times are co-run observations. The fast FP64 recovery is an
advantage of using residual curvature, not a different derivative from backprop.
No strict FP32 convergence is claimed: both FP32 line searches stall near 1e-9,
with useful parameter recovery but without meeting 1e-14. Tolerances are unchanged.

A local FP32 grid at rounded truth +/- four ULPs shows nonmonotone losses around
1.16e-9–5.08e-9, with exact zero at the exact target. JVP/reverse gradients at the
stalled and +4-ULP points agree within 2.92e-11 absolute. AD differentiates selected
arithmetic, not its rounding jumps; this is local numerical roughness, not a hard
positive loss floor or evidence that one AD mode converges better.

## Qualification and physical checks

Twelve sampled gamma product checks pass on CPU/CUDA FP32/FP64, plus five shared
parameter audits per optimization. Sampled FP32 relative JVP/VJP discrepancy is
at most 7.40e-7; FP64 at most 3.11e-15. Shared-point terminal velocities are bitwise
identical. Independent FP64 scalar differences agree within 3.06e-7 relative.
Full state JVPs at gamma 1.72 match independent central differences at epsilon 1e-7:
relative norms x/v/rho/p/u = 1.88e-7/7.00e-7/9.20e-7/1.45e-7/8.69e-7.
Coarser perturbations are branch/conditioning sensitive; smaller ones show
roundoff growth. All perturbations are retained, without tolerance widening.
The plotted field tangent is a material-particle sensitivity, not an Eulerian remap.

For three CPU64 profile states, gamma derivatives of total momentum and energy
are below 2.76e-17 and 9.62e-17, consistent with fixed initial mass/velocity/u.
All six representative trajectories use Vispy and native viewer registration;
all 2406 frames fully decode and initial/middle/final frames were inspected.
Selected-best terminal velocities match optimizer outputs bitwise. Independent
FP64 reductions over their recorded states give peak energy-relative drift
6.713e-7, absolute momentum 9.744e-8, zero mass drift, positive density/u,
minimum cyclic gap 1.44958e-4 and cyclic winding1 (no particle-order crossing).
Endpoint checks also pass for selected train/held-out trajectories in all four
optimizations. Videos show stored fields: initial pressure is the casebuilder
field before the first RHS recomputes EOS with trial gamma. Repeated short
optimization/FD evaluations omit individual media as declared; representative
initial, target and four selected-best trajectories are retained separately.

The initial disposable smoke failed from an unbound temporary deletion in a
primal-only measurement branch, corrected before scientific source freeze.
The successful smoke and failed log are retained. It was a harness error; no AD
implementation repair or numerical model change was made in this follow-up.

## Sources, gates and evidence

Library source remains frontend b7664d42 / Core2054c77; integrators33df9b94,
boundaries5ac7bf1 and remote531547ed are unchanged. Package Python hashes agree
between all four matched runs; final tracked source differences from those
qualified baselines are empty. Four reused native libraries match read-only
archived hashes. This is not a fresh C++ build. Distinct source-import,
Warp-launch and installed-without-Warp gates remain the unchanged owners' prior
qualified evidence in the inverse-validation report; benchmark success is not
substituted for those separate gates. Whole-trajectory CUDA graph capture and
higher-order AD are not claimed here.

Scientific owner frozen initially at research99cae7c; complete research sources
and replay instructions are committed at **6c76b04** on
`codex/native-inverse-validation-20261110`. All actual arguments, runtime,
package source origins/hashes, library hashes, raw timings, states, plots/PDFs,
video/viewer IDs, perturbation controls and logs are retained. GPU jobs were
sequential under `/tmp/warpsph-gpu-coordination/gpu.lock`; all own workers/monitor
are finished. Existing sealed archives/finalizers were not modified or rerun.
No source/default/primal arithmetic/tolerance changes; no merge or push.

New receipt:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-gamma-jvp-comparison-20261110/qualification-r1`

256 payload files, 145959176 bytes; manifest SHA-256:
`245467058c4b23d7cbff75b55e264bb195448f1fcb5dd11a11de86452dfbdb7f`.
An independent process rehashed every payload file and the manifest successfully.
Original run files remain in place. Figures are under receipt
`runs/analysis-final-r1/` (compact convergence, per-precision curves, compute/memory,
Gauss–Newton and FP32 ULP plot); full state sensitivities are under
`runs/state-sensitivity-figures-r1/`. This is separate from the earlier completed
port and the still-blocked physical dam-break placement/motion work.
