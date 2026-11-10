# Chaotic trajectory gradients and native SPH

Literature assessment, 10 November 2026. This adds interpretation to I9; it does
not change its failed independent-gradient gate, qualify physical chaos, or
repair an AD owner. No new simulation or production implementation was needed.

## Papers matching the user's recollection

The closest classical match is Blonigan, Gomez and Wang (2014),
[Least Squares Shadowing for Sensitivity Analysis of Turbulent Fluid Flows](https://arxiv.org/abs/1401.4163),
especially its introduction and equation (2). It explains why differentiating a
long finite initial-value trajectory need not approach the derivative of its
infinite-time statistical average. Its examples include homogeneous isotropic
turbulence and the Kuramoto–Sivashinsky equation. This is a strong match to the
recollection, not a certain identification of the intended title.

A particularly relevant follow-up is Chandramoorthy, Wang, Wang and Tucker
(2019), [Toward computing sensitivities of average quantities in turbulent flows](https://arxiv.org/abs/1902.11112),
sections 2.1–2.3. It discusses conventional tangent/adjoint failure, expensive
ensemble sensitivities, and cases where shadowing trajectories do not give the
correct statistical response. Its proposed space-split method is derived under
simplifying stationary-density assumptions and illustrated with low-dimensional
maps; it is not a ready-made general turbulent-SPH implementation.

Blonigan et al. (2017), [Toward a chaotic adjoint for LES](https://arxiv.org/abs/1702.06809),
section 3, makes the tangent/adjoint connection explicit and discusses the cost
of shadowing approaches. These papers concern difficulties with conventional
sensitivity methods, rather than proving every gradient-based flow design task
impossible.

## Why this can happen with either AD direction

Our discrete step can be written as `z[n+1] = F[n](z[n], theta)`. With
`A[n] = dF[n]/dz` and `B[n] = dF[n]/dtheta`, a direction satisfies

```
v[n+1] = A[n] v[n] + B[n] dtheta
```

For a sum of losses, reverse propagation uses

```
lambda[n] = A[n]^T lambda[n+1] + dloss[n]/dz
```

Both contain the same long Jacobian products. A conventional discrete adjoint
changes how the derivative is evaluated and its cost for many controls; it does
not remove unstable trajectory directions. Exact checkpoint replay changes
storage. Implicitly differentiating a converged per-step pressure/root solve
changes the step's derivative implementation, but not this composition issue.
This application to our code follows from the discrete chain rule and the
instability argument in the 2017 paper.

For a chaotic stationary system, a time average may settle while its pathwise
derivative grows: exchanging the differentiation and infinite-time limit is not
generally justified. Dividing an exponentially amplified contribution by the
window length does not guarantee a bounded sensitivity. A finite-time AD result
can nevertheless be the correct local derivative of that chosen mathematical
trajectory. Its useful linear neighborhood may become too small to resolve or
to guide practical optimization.

This last distinction is also emphasized by Metz et al. (2021/2022),
[Gradients are Not All You Need](https://arxiv.org/abs/2111.05803). Their examples
show formally correct gradients becoming poor optimization signals, and gradient
variance growing even when averaging makes the loss itself look smoother.
Merely averaging more very long pathwise gradients is therefore not a guaranteed
practical remedy.

## What our existing evidence does and does not establish

The numbers below are from the unchanged
[I9 report](native_long_adjoint_2026_11_10.md), not from a new experiment.

| Observation | Interpretation supported here |
|---|---|
| Velocity tangent RMS grows from .03176 to 2144.78, a factor of 67,536 | Severe finite-time directional amplification. This is not a measured maximal Lyapunov exponent. |
| Long VJP/JVP signed products agree, while both disagree with resolved phase differences | Consistent forward/reverse actions do not establish a useful finite-scale gradient. They can share a conditioning problem or a defect. |
| Smaller FP32 perturbations already worsen the initial-condition difference | Rounding limits an independent difference before the long hydrodynamic composition. |
| Fresh-search local checks at common rounded states pass the declared criteria | Evidence against an obvious isolated local failure, not certification of every historical operator or branch. |
| Half dt changes the entropy score by .01169%, versus terminal velocity by 6.270% | A relatively stable scalar value can coexist with a sensitive trajectory. Its derivative still requires its own check. |

The nonconvergent long finite differences are not independent true derivatives.
The present evidence is consistent with chaotic sensitivity but does not separate
physical instability, particle discretization, selected-branch changes, initial
FP32 quantization, and a possible unisolated implementation error.

SPH does not escape the Jacobian-product argument: positions, velocities, density,
energy and histories form its state just as grid unknowns do. Membership changes,
compression switches, surface/contact flags, and positivity/fallback decisions add
possible nonsmoothness. Smoothly vanishing kernel support can soften a neighbor
entry/exit; changing a neighbor index alone does not prove a derivative jump.

For periodic domains, wrap crossings can also make coordinate differences look
large without a correspondingly large physical change. Compare minimum-image
separations and permutation-invariant coarse density/momentum/energy fields,
alongside labelled-particle errors. This is a diagnostic precaution, not an
explanation already established for the user's observed particle excursions.

## Which optimization question do we actually want?

Initial-condition phases or positions influence a finite transient. Within one
ergodic component and the same conserved-invariant sector, an asymptotic average
can lose dependence on those initial conditions. Optimizing that average then
changes the design question and may remove the intended control signal. Our
unforced decaying vortices and the single dam-break are transient; neither is an
established stationary chaotic attractor for applying a statistical-response
algorithm. Changing initial energy or total mass can change the invariant sector,
so the initial-condition independence argument is conditional.

Gamma, transport coefficients, forcing, and fixed obstacle geometry can instead
change the evolution law throughout the run. A stationary statistical-response
problem can be meaningful for such parameters, even though a conventional long
trajectory derivative is ill-conditioned. Gamma is not protected by being scalar:
its `B[n]` contribution is repeatedly propagated. A gamma-dependent entropy
objective also has an explicit parameter derivative. Keep this direct term and
state response distinct in qualification.

Ni and Talnikar's [NILSAS paper](https://arxiv.org/abs/1801.08674)
(JCP 2019) constructs bounded adjoint shadowing directions and demonstrates a
weakly turbulent three-dimensional cylinder flow. Its formal assumptions include
smooth hyperbolic dynamics and a suitable attractor. Work depends on resolving
the unstable subspace, not simply on a single ordinary backward pass. The paper
itself does not claim applicability to every chaotic system. Our switched,
dissipative particle map and its conserved/symmetry directions need an explicit
formulation and validation; neither smooth invertibility nor the required
statistical assumptions can be assumed.

For later neural solver training, List, Chen and Thuerey's
[Learned Turbulence Modelling with Differentiable Fluid Solvers](https://arxiv.org/abs/2202.06988)
(JFM 2022), section 6, is relevant. Limited backpropagation subranges stabilize
training and longer unrolls eventually saturate. Their step counts are specific
to their cases and time scales, not a universal SPH horizon. Truncating gradients
would change our exact finite-trajectory derivative, so it must be declared as a
biased training strategy rather than an AD repair.

## Consequences for the next increment

1. Keep the current local AD checks and long-gradient failure intact. Establish
   an empirical useful horizon using normalized tangent growth, precision,
   epsilon sweeps, branch schedules, and physically meaningful field observables.
   Renormalized growth across multiple directions/windows would be needed before
   calling the result a Lyapunov measurement.
2. For a finite dam-break design, specify a finite-resolution expected dissipation
   objective across controlled initial perturbations. Evaluate finite design
   changes on held-out realizations with work/energy closure. Ensemble smoothing
   changes the objective; it must be explicit. More samples of unstable pathwise
   gradients alone are not a cure. Shooting/windowing must retain continuity and
   all necessary control dependencies to remain an exact transient derivative;
   simply detaching checkpoints is biased.
3. For a genuinely long statistical adjoint demonstration, first establish a
   sustained stationary flow and a persistent parameter such as gamma, physical
   viscosity, or a fixed baffle. Then qualify a statistical-response estimator
   against confidence-bounded parameter sweeps and increasing observation time.
   Shadowing and space-split methods are candidates with substantial qualification
   requirements, not an approved replacement already known to work here.

The literature makes a conditioning explanation plausible and changes how we
should choose the next useful task. It does not retroactively turn I9 into a
qualified gradient or justify enlarging its tolerance. I7/I8's separate analytic
boundary AD, energy-budget and robustness blockers remain.
