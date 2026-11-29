"""Advance the frontend's planar bodies once per accepted fluid step."""
from .integrate import integrateRigidBody
from .update import updateBodyParticlesWCSPH


def advanceBodies(system, dt, schemeConfig, *, stepLoads=None):
    """Advance poses and update the bodies' sampled wall and ghost particles.

    When supplied, `stepLoads` contains the mean force and torque over the
    accepted step, in body order with shape `(B, 2, 3)`. Its two channels hold
    pressure and viscous loads. Prescribed bodies report their load and retain
    their prescribed velocities. Dynamic bodies require current loads and
    positive mass and inertia. The solver owns force calculation and stage
    weighting.
    """
    bodies = schemeConfig.rigidBodies
    for body in bodies:
        body.requireSampledParticles()
    if stepLoads is None:
        if any(body.dynamic for body in bodies):
            raise ValueError('Dynamic rigid bodies require loads for the accepted step')
    else:
        positions = system.state.positions
        if (stepLoads.shape != (len(bodies), 2, 3) or stepLoads.dtype != positions.dtype
                or stepLoads.device != positions.device):
            raise ValueError('Step loads must have shape (B, 2, 3) and match the particle dtype and device')
        stepLoads = stepLoads.clone()

    for row, body in enumerate(bodies):
        body.load = None if stepLoads is None else stepLoads[row]
        linearAcceleration = angularAcceleration = None
        if body.dynamic:
            net = body.load.sum(dim=0)
            linearAcceleration, angularAcceleration = net[:2] / body.mass, net[2] / body.inertia
        integrateRigidBody(body,
            0 if linearAcceleration is None else linearAcceleration,
            0 if angularAcceleration is None else angularAcceleration, dt)
        system.state = updateBodyParticlesWCSPH(
            system.state, body, linearAcceleration=linearAcceleration, angularAcceleration=angularAcceleration)
