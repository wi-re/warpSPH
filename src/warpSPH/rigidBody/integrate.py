"""Advance rigid velocity, then pose with the updated velocity.

Weakly-compressible dynamic analytic bodies consume the booked pressure/viscous
loads and gravity. Prescribed bodies and legacy projection coupling pass zero
acceleration. The analytic contact impulse is not part of those booked loads.
"""

__all__ = ['integrateRigidBody']


def integrateRigidBody(rigidBody, dudt, dwdt, dt):
    rigidBody.angularVelocity = rigidBody.angularVelocity + dwdt * dt
    rigidBody.linearVelocity = rigidBody.linearVelocity + dudt * dt
    
    rigidBody.orientation = rigidBody.orientation + rigidBody.angularVelocity * dt
    rigidBody.centerOfMass = rigidBody.centerOfMass + rigidBody.linearVelocity * dt

    return rigidBody
