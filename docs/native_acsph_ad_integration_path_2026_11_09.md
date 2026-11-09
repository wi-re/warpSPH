# ACSPH reuse of the residual-adjoint foundation

Production `dualTime.py`, `iterate` and `solveDualTime` are unchanged. Full
ACSPH/dynGPUSPH native wrapper porting is outside this increment. The qualified
foundation is generic first-order residual differentiation and an opt-in native
IISPH pressure residual solve; it is not a claim of native ACSPH spatial AD.

## Root definition

A future adapter should pack fluid position increments, fluid velocities and
independent fluid pressures into z. Construct world positions through
`positionCoordinates`, apply the current-stage wall pressure/velocity closures,
then expose three physical blocks:

1. `v_bounced - BDF_x` on position rows;
2. `spatial_velocity_residual - BDF_v` on momentum rows;
3. the spatial pressure/continuity residual on pressure rows.

Normalize all three blocks in physical units. Gauge/contact constraints must
complete this residual, not be hidden in a pseudotime update. `pointImplicit`,
RK tableau and dtau are iteration/preconditioning choices; they do not belong
to an assumed converged physical root unless they actually change its equations.
The current epsilonV test measures the first block only. It does not certify
momentum, continuity, wall closure consistency, gauge, compatibility or rank.
A solve stopped by epsilonV or its iteration cap must fail the implicit root
certificate until *every* required normalized block is small. The production
algorithm's derivative remains available only through a separately qualified
finite iteration rule, retaining its actual RK stages and stop/branch semantics.

## Continuous history and position precision

Expose xPrev, xPrev2, vPrev, vPrev2, body/wall accelerations, coefficients,
geometry, rest-density/material data and real timestep as explicit parameters.
BDF startup and BDF2 use their actual history availability; history aliases are
independent argument slots and accumulate once in autograd.

For the incremental representation, retain
`BDF_x = alpha*increment - gamma*previousPositionStep` and
`BDF_v = alpha*(v-vPrev) - gamma*(vPrev-vPrev2)`.
Treat origin, positionLow and previousPositionStep as continuous history. Avoid
forming an absolute-position difference for BDF. Keep compensated-position
updates and the coordinate representation identical to the primal; additions
that lose an increment in FP32 cannot be repaired by relabeling their derivative.
Cross-step adjoints must connect both the increment and low/history updates.

## Geometry, gauge, contact and surface decisions

Freeze CSR membership, winding and discrete flags only; keep positions, supports,
volumes, moment/closure geometry and boundary coordinates continuous. Freeze
surface redetection flags on the selected branch first, and retain continuous
lambdas/taper/renormalization dependencies. Flag/rank changes require a new
linearization and explicit nonsmooth semantics.

Reapply wall pressure interpolation and velocity closures *inside* each residual
evaluation. Wall geometry, wall/body acceleration and boundary histories become
parameters. A one-time detached wall pressure would drop the Robin dependence.
For pressure projection/contact, first support fixed strictly active/inactive
sets and noncontact smooth cases. `clamp_min` equality, cavity/isolated flags,
wall bounce and complementarity transitions need declared selected-branch or
semismooth rules; a projected iteration's fixed point is not automatically the
unprojected spatial root. Isolated pressure rows and fluid masks require matching
unknown restrictions. Do not assume that a constant pressure is a right null
mode for every wall/contact closure. Validate left/right modes, compatibility
and the gauge in the actual linearization, then reduce or border consistently.

## Practical integration sequence

First add an eager `DualTimeResidual` adapter for a frozen smooth fluid-only
problem, built from the physical blocks above and actual BDF helpers. Qualify its
native spatial JVP/VJP independently before using implicitSolve. Check tiny
explicit Jacobians, all history slots, independent directional differences and
controlled pseudotime unrolling. Reject unconverged roots. Next add explicit
pressure gauge/restrictions, then current-stage sampled wall closures, then fixed
surface/contact active sets. Use general transpose GMRES until its properties
justify something else; provide a separate transpose preconditioner and verify
its original residual. Measure gradient sensitivity to both primal and adjoint
tolerances. Only then connect short real-step trajectories and checkpointed
history storage. Whole-solve graph capture is currently unsupported because
convergence verification reads the host.

## Isolated feasibility control

`test_nativeDualTimeAdjointFeasibility.py` uses the actual `DualTimeProblem`,
`bdfSource` and `positionCoordinates` helpers in a small coupled incremental
position/velocity/pressure residual with a linear spatial stand-in, a pressure
gauge and continuity compatibility multiplier. It checks implicit gradients of
timestep, body force, both velocity histories, previous position step, origin,
low part, stiffness and gauge against differentiation of a tiny dense solve.
The physical residual, gauge and zero compatibility multiplier are checked.
A deliberately wrong pressure demonstrates that a tiny position block alone
can coexist with a large momentum residual. A large-origin control confirms the
BDF increment is never replaced by absolute-position subtraction. Both CPU
precisions pass. This is feasibility of the reusable formulation, not a native
ACSPH spatial derivative or a qualification of its production stop test.
