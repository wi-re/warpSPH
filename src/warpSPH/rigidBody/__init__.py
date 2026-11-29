"""Frontend-owned planar rigid-body pose, loads and sampled wall kinematics.

The pose is the centre of mass and a single angle in radians. The transform
maps rest coordinates to world space. Solvers calculate physical forces
at their interactions and can accumulate force and torque into body rows.
The shared accepted-step update advances the pose and publishes loads when
the solver supplies them. Registered solvers currently use prescribed
motion and support varies by scheme.
"""

from .build import buildRigidBody
from .ghostParticles import addBoundaryGhostParticles
from .integrate import integrateRigidBody
from .loads import accumulateBodyLoads
from .stages import advanceBodies
from .transformation import getTransformationMatrix
from .update import updateBodyParticlesWCSPH

__all__ = [
    'buildRigidBody',
    'addBoundaryGhostParticles',
    'integrateRigidBody',
    'accumulateBodyLoads',
    'advanceBodies',
    'getTransformationMatrix',
    'updateBodyParticlesWCSPH'
]