# Quartz solver-in-the-loop candidates

Design assessment, 10 November 2026. These are proposed experiments, not a user
selection, implementation commitment, training result, or production default.

Current priority (user clarification): establish trainability, useful physical
behavior and resolution transfer. Runtime is a descriptive measurement; fair
compute speedup over explicit SPH is a much later question. This supersedes the
initial acceleration-first ordering. Bounded learned reconstruction/limiting,
parameterized through known operators, is now the proposed main physics candidate;
the user has not selected a specific experiment. Pressure warm starts remain a
useful alternative for studying learned finite-iteration maps.

Before choosing network capacity, define what the learned quantity represents:
a physical coefficient, an h-dependent numerical regularization, or a correction
to a particular discrete update. These have different resolution limits. Relative
coordinates divided by support and dimensionless features help express the rule,
but do not by themselves make it independent of sampling or support size.

Prefer learned scalar coefficients/controls feeding known conservative operators
over unrestricted per-particle state updates for the initial integration. Declare
whether neighborhoods shrink with h or retain a fixed physical receptive scale;
compare volume-weighted neighbor aggregation against density-sensitive attention.
Normalization/partition-of-unity alone does not establish operator consistency,
polynomial reproduction, positivity or entropy admissibility. Keep continuous
geometry dependencies and frozen-topology derivative semantics explicit.

Use physical-time horizons and common coarse/volume-averaged observables across
resolutions. Compare the learned component's transfer error against the native
solver's own discretization change; do not demand identical finite-resolution
predictions. Train on more than one spacing and hold out both coarser and finer
resolutions, varied particle disorder and neighbor counts, plus separate ICs.
Fixed physical transport and support-dependent artificial regularization must
be distinguished. Pressure tests also need operator/RHS normalization and gauge
semantics. This defines an experimental question, not a guaranteed transferable
neural operator or a new qualified native capability.

## Local basis inspected

Local Quartz has `WindowTransformer`, `WindowUNet`, graph attention, and a graph
U-Net. Learned modules belong in `quartz_nn`; geometry remains in `quartz`.
The graph/hierarchy and shock-tube work inspected here includes unrelated local
uncommitted files on top of Quartz HEAD785c57c. A future experiment must pin the
actual source snapshot, not claim that HEAD contains those additions. No Quartz
file was changed and no existing tests or measurements were rerun.

`benchmarks/shock_tube/README.md` already describes CRKSPH and exact-reference
Sod families, whole-configuration splits, contact/equilibrium checks and several
learned graph operators. This is an autonomous surrogate experiment, not a
correction inside the native SPH step. Its reports do not establish a trained
attention model outperforming the solver.

On the native branch, `iisph/solver.py` initializes normalized pressure with
`0.5 * previousPressure / rho0`, then applies relaxed Jacobi with optional
nonnegative projection. It is not a generic symmetric Poisson/CG solve.
`iisph/adjoint.py` separately supports an unconstrained fluid-only fixed-CSR
Dirichlet residual; it does not qualify the production clamped algorithm or a
large closed-domain pressure nullspace formulation.

`meshless/operators.py` exposes a useful limiter seam: gradient reconstruction,
per-particle factors `aRho/aVel/aP`, then native face limiting and Riemann fluxes.
The six factor/gradient fields already have native first-order products. There
is not yet a public learned-factor callback; an optional hook and qualification
would be implementation work. Closure-none, full-rank fixed-topology AD scope
remains in force.

## 1. Learned pressure initialization

Proposed pipeline:

```
particle geometry + equation data + previous pressure
  -> Quartz pressure correction
  -> constrained initial iterate
  -> K actual solver iterations
  -> residual / pressure-acceleration training loss
```

Use dimensionless equation features: current residual at the historical initial
iterate, diagonal/scales, density defect, predicted velocity information, support,
and boundary/fixed-coordinate metadata. Add pressure history only when present
at inference. A coarse-to-fine Quartz U-Net is a plausible architecture because
pressure coupling is nonlocal; compare a cheap local MLP/message baseline rather
than assuming attention is required. Bound corrections and preserve the actual
pressure/gauge/Dirichlet constraints of the selected solve. Graph transfer
conservation does not itself provide a valid pressure multigrid scheme.

The crucial training semantics: the solution of a unique converged residual is
independent of its initializer. Core's implicit adapter correctly returns zero
warm-start gradient. Train the finite iteration map using actual updates, with
K varied across a small ladder such as 1/2/4/8, and normalized residual losses.
Pressure-acceleration error against a converged reference is useful for preventing
a residual-only loss from overlooking physically important modes. This agrees
with the finite-unroll formulation in
[Learning to Warm-Start Fixed-Point Optimization Algorithms](https://arxiv.org/abs/2309.07835).
Iteration count is an evaluation metric, not a conveniently differentiable loss.
Do not use a converged-root adjoint as the initializer gradient.

First verify the fixture on the supported fluid-only Dirichlet pressure system.
Then qualify a fixed-budget adapter to the actual clamped Jacobi update before
claiming a free-surface warm start. Keep its selected projection derivatives;
check the original physical residual and constraints independently of the
production signed stop statistic. Start around 4k/16k particles and evaluate
64k after measuring model/hierarchy overhead; sizes are proposed, not measured.

At deployment run the existing solver to the same criterion, with existing
failure reporting and a conventional-initializer fallback. Compare zero, actual
historical carry, extrapolated carry, local model and hierarchical attention.
Record total time including feature formation, partition/hierarchy construction,
inference, remaining iterations and checks, without requiring a speedup. Report
tail failures and residual histories; trainability and resolution transfer are
the immediate success criteria. Use whole held-out trajectories,
geometries and resolutions. Long inference runs need not require long physical
trajectory backpropagation. This would test acceleration, not improved physical
accuracy or a statistical adjoint.

## 2. Learned reconstruction / dissipation control

Proposed pipeline:

```
current particle/neighbor features
  -> Quartz continuous bounded control
  -> admissible reconstruction + existing native flux/update
  -> refreshed short physical rollout
  -> coarse field / wave accuracy and physical diagnostics
```

Start with MFM, then qualify MFV separately because mass exchange changes the
update. Use a planar shock tube with enough transverse particles for a full-rank
2D geometry, pressure-balanced contact and smooth acoustic/vortex controls;
add shock–vortex interaction after these pass. Existing Quartz Sod families
supply useful data/reference infrastructure, but their one-dimensional surrogate
is not automatically the full-rank 2D native experiment.

Predict a continuous limiter/dissipation control and enforce declared admissible
bounds after the network. Avoid a hard learned shock/not-shock switch as the
first trainable interface. Preserve shared face fluxes and their conservative
updates; do not independently correct particle velocity/energy. No arbitrary
bounded output automatically proves positivity, entropy stability or TVD.
A particularly conservative first hook can only strengthen the existing limiter;
that restricted class cannot undo baseline diffusion. Any relaxation/blending
that could sharpen shocks must have its own admissibility argument and tests.

Use small corrected rollout windows (proposed 4/8/16 accepted steps), fresh stages
and current predicted geometry; compare one-step fitting with solver-in-loop
training. Use analytic Riemann profiles/cell averages where valid, and converged
numerical references for smooth or multidimensional interactions. Do not match
particle identities across different resolutions or optimize discontinuous shock
point samples as if they were smooth ground truth. Held-out jump strengths,
gamma values, boosts, reversal and resolution help distinguish a learned rule
from memorized locations. Report shock width, contact smearing, ringing,
positivity, entropy and mass/momentum/energy alongside error and end-to-end cost.

This is a closer SPH analogue of
[Solver-in-the-Loop](https://arxiv.org/abs/2007.00016): the learned output changes
the next physical state and the following network inputs. Short rollout training
and much longer held-out inference are distinct; no reliable long chaotic
pathwise gradient is assumed. Do not bypass the I9 failed-gradient gate.

## Scope and next decision

No implementation or training started. Choose the scientific question and learned quantity first; pressure initialization
and physical limiting remain candidate tasks. Do not prioritize an acceleration
claim over trainability, stability and resolution transfer. For either, use separate isolated
integration worktrees, preserve unrelated Quartz changes by an explicit source
snapshot, keep research/evidence external, and start with independent model-weight
VJP/JVP/directional checks through the real chosen solver seam. No higher-order
AD contract is needed for these first-order training losses. I7/I8 analytic wall,
energy and stability blockers remain separate, and production ACSPH is unchanged.
