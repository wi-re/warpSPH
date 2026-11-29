"""Shared projection stages with force and boundary choices stated by callers."""

import torch


class ProjectionBodies:
    """Rigid part of C and F for a fixed-geometry pressure solve."""

    def __init__(self, wall, state, ratio):
        from ...rigidBody.stages import inverseBodyMass

        self.wall = wall
        self.state = state
        self.inverse_mass = inverseBodyMass(wall.rigid_bodies)
        self.fluid = state.kinds == 0
        self.scale = torch.where(self.fluid, state.masses/ratio.square(), 0.)
        self.loads = wall.rigid_loads[0]
        self.rate = torch.empty_like(state.masses)

    def reaction(self, normalized_pressure):
        weight = self.scale * normalized_pressure
        return self.wall.rigid_gradient(self.state, weight, self.loads, 'transpose')

    def density_rate(self, field, *, diagonal=False):
        self.wall.rigid_gradient(self.state, field, self.rate, 'quadratic' if diagonal else 'forward')
        self.rate.mul_(self.scale if diagonal else self.fluid)
        return self.rate.neg_()

    def diagonal(self):
        return self.density_rate(self.inverse_mass, diagonal=True)

    def pressure_response(self, pressure):
        return self.density_rate(self.inverse_mass*self.reaction(pressure))


def projectionBodies(wall, state, density_ratio):
    if getattr(wall, 'rigid_bodies', ()):
        return ProjectionBodies(wall, state, density_ratio)
    return None


def projectedBodyViscosity(state, scheme):
    if state.rigidPose is not None:
        return scheme._fluxbridgeWall.rigid_loads[1].clone()
    return None


def kickProjectedBodies(state, dt, scheme, load, *, gravity=False):
    if load is not None:
        from ...rigidBody.stages import coupledBodyAcceleration
        state.rigidVelocity = state.rigidVelocity + dt*coupledBodyAcceleration(scheme, load, gravity=gravity)
        # The kicked body velocity enters the following wall laws: update explicitly.
        scheme._fluxbridgeWall.update_body_velocities(state)


def finishProjectedBodies(update, state, dt, viscosity, divergence, density=None):
    if viscosity is not None:
        pressure = divergence.rigidPressureLoad
        if density is not None:
            pressure = pressure + density.rigidPressureLoad
        update.rigidLoads = torch.stack((pressure, viscosity))
        state.rigidPose = state.rigidPose + dt*state.rigidVelocity


def carryProjectionFields(destination, source):
    """Copy the advanced map's fields without inventing warm-start semantics."""
    for name in (
        "positions",
        "velocities",
        "densities",
        "supports",
        "pressures",
        "soundspeeds",
        "surfaceIndicators",
        "surfaceNormals",
        "surfaceLambdas",
    ):
        value = getattr(source, name, None)
        if value is None:
            continue
        target = getattr(destination, name, None)
        if target is not None and torch.is_tensor(target) and target.shape == value.shape:
            target.copy_(value)
        else:
            setattr(destination, name, value.clone() if torch.is_tensor(value) else value)


def requireProjectedStep(system, config, schemeName):
    """Refuse a full-map callback under a multistage legacy ODE driver."""
    if getattr(system, "_projectedStepActive", False):
        return
    from warpSPHIntegrators.schemes import IntegrationSchemeType as I

    if getattr(config, "integrationScheme", None) in (
        I.forwardEuler,
        I.explicitEuler,
        I.semiImplicitEuler,
    ):
        return
    raise ValueError(
        f"{schemeName} advances a full projected state map; use the package ProjectedStep driver "
        "or a legacy single-evaluation Euler driver, rather than repeating it as an ODE RHS"
    )
