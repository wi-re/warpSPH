"""Explicit-Euler pose integrator for a `RigidBody`: advances its velocity by
`dudt`/`dwdt`, then its orientation and centre of mass by the updated velocity.
The systems pass `dudt=dwdt=0`, so a body follows the velocity its case set.
"""

__all__ = ['integrateRigidBody']


def integrateRigidBody(rigidBody, dudt, dwdt, dt):
    rigidBody.angularVelocity = rigidBody.angularVelocity + dwdt * dt
    rigidBody.linearVelocity = rigidBody.linearVelocity + dudt * dt

    rigidBody.orientation = rigidBody.orientation + rigidBody.angularVelocity * dt
    rigidBody.centerOfMass = rigidBody.centerOfMass + rigidBody.linearVelocity * dt

    return rigidBody
