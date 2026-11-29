"""Accepted rigid-body updates: prescribed motion of particle-sampled bodies."""
from .integrate import integrateRigidBody
from .update import updateBodyParticlesWCSPH


def advanceBodies(system, dt, schemeConfig):
    """Advance every body's prescribed pose and move its boundary/ghost particles."""
    for body in schemeConfig.rigidBodies:
        body = integrateRigidBody(body, 0, 0, dt)
        system.state = updateBodyParticlesWCSPH(system.state, body)
