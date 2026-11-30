"""Planar rigid bodies on the particle state.

The state carries each body's static description and its integrated pose and
velocity; the integrator advances them per stage with the particles. A scheme
that supplies body loads gives each evaluation a `(B, C, 3)` stage load that
its operations add force and torque into, and dynamic bodies accelerate under
it. Only the delta-SPH step supplies one, with gravity as its only
contribution so far; the other schemes take prescribed motion.
"""

from .build import attachRigidBodies, buildRigidBodies, buildRigidBody
from .ghostParticles import addBoundaryGhostParticles
from .loads import BodyLoadChannel, accumulateBodyLoads, newStageBodyLoads
from .transformation import getTransformationMatrix
from .update import bodyRates, placeBodyParticles, placeRows

__all__ = [
    'attachRigidBodies',
    'buildRigidBody',
    'buildRigidBodies',
    'addBoundaryGhostParticles',
    'BodyLoadChannel',
    'newStageBodyLoads',
    'accumulateBodyLoads',
    'bodyRates',
    'getTransformationMatrix',
    'placeBodyParticles',
    'placeRows',
]
