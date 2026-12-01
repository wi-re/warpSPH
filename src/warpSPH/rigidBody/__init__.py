"""Planar rigid bodies on the particle state.

The state carries each body's static description and its integrated pose and
velocity; the integrator advances them per stage with the particles. A scheme
that supplies body loads gives each evaluation its `StageLoads`: the force
and torque on each body and on each boundary primitive, per channel. The
pressure and viscous channels measure the fluid's load; dynamic bodies move
under their weight alone. Only the delta-SPH step supplies loads; the other
schemes take prescribed motion.
"""

from .build import attachRigidBodies, buildRigidBodies, buildRigidBody, sampledWallRows, withRoster
from .ghostParticles import addBoundaryGhostParticles
from .loads import (BodyLoadChannel, StageLoads, accumulateBodyLoads, newStageBodyLoads, newStageLoads,
                    reduceStageLoads, wallForces)
from .transformation import getTransformationMatrix
from .update import bodyRates, placeBodyParticles, placeRows

__all__ = [
    'attachRigidBodies',
    'buildRigidBody',
    'buildRigidBodies',
    'sampledWallRows',
    'withRoster',
    'addBoundaryGhostParticles',
    'BodyLoadChannel',
    'StageLoads',
    'newStageBodyLoads',
    'newStageLoads',
    'accumulateBodyLoads',
    'reduceStageLoads',
    'wallForces',
    'bodyRates',
    'getTransformationMatrix',
    'placeBodyParticles',
    'placeRows',
]
