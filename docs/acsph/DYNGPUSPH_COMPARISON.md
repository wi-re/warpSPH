# ACSPH paper and source comparison

Use [paper equations](PAPER_EQUATIONS.md) for the published method and
[reference presets](REFERENCE_PRESETS.md) for the executable comparison setup.
The external reference is dynGPUSPH `FSI_devel@2dbc27a`; it is separate from
warpSPH's native backend. Matching source behavior alone does not justify a new
default, and a native primal port does not complete ACSPH spatial AD.

## Source-specific controls

Keep effective viscosity, original initial conditions, physical/pseudo clocks,
particle counts, pressure/velocity histories and stage evaluations matched.
The source traversal counts for shift/remap and cached-shift BDF history are
explicit restored-source controls. They must survive analytic-wall integration;
do not silently replace them with a single-count or mesh-relabeled history.
Inherited traversal quirks are source behavior, not paper formulas.

The source includes an acoustic `beta*h*grad(div(v))` momentum term absent from
the final paper momentum equation. Preserve its explicit control and document
source/paper differences; removing it is not a generally established stability
repair. The source build retains its integer-division and convergence quirks.
Reference presets explain the relevant compiler flags and coefficients.

Future comparison runs use the actual maximum fluid speed after velocity remap
for timestep selection under the adopted local defaults. Distinguish that choice
from source-bug emulation. Pressure diffusion, wall bounce, edge relaxation,
shifting and remapping controls must remain visible in resolved configurations.

## Interpretation

Source-count/history controls do not establish universal accuracy. TGV pressure,
wedge residual motion and convergence differences remain owner-plan limitations.
Visual corner behavior alone is not a reason to invent a force, filter or operator.
Preserve failed controls and frozen reference sources. Validate field/clock/history
transfer explicitly before comparing a restarted state; a promoted FP32 state is
not a fresh all-FP64 numerical control.

Current decisions and open work live in [ACSPH_PLAN.md](../../ACSPH_PLAN.md) and
[ACSPH_REFACTOR_PLAN.md](../../ACSPH_REFACTOR_PLAN.md). Historical defect ledgers,
per-variant tables and run records are in the [external archive](../development-artifacts.md).
