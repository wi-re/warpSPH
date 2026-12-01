"""`RigidBody`, the static description of one planar rigid body.

A body's pose `(x, y, theta)` and velocity `(v_x, v_y, omega)` are not part of
this description. They are rows of the particle state's integrated
`bodyPoses` and `bodyVelocities`, advanced per Runge-Kutta stage like the
particles (`rigidBody/update.py`). The state's `rigidBodies` tuple holds these
descriptions in row order. Rest-frame particle and ghost positions are
relative to the centre of mass at zero orientation.
"""

__all__ = ['RigidBody', 'SampledWallRows']

from .moduleConfigurations.boundaryConditions import BCType
import torch
from dataclasses import dataclass, field
from warpSPHIntegrators.state.fields import register_clone_handler


@dataclass(slots = True)
class RigidBody:
    mass: torch.Tensor
    inertia: torch.Tensor

    # Rest positions are relative to the centre of mass.
    particlePositions: torch.Tensor
    particleVelocities: torch.Tensor
    particleMasses: torch.Tensor
    particleUIDs: torch.Tensor
    particleIndices: torch.Tensor
    particleBoundaryDistances: torch.Tensor
    particleBoundaryNormals: torch.Tensor

    ghostParticlePositions: torch.Tensor
    ghostParticleIndices: torch.Tensor
    ghostParticleUIDs: torch.Tensor
    ghostParticleBoundaryDistances: torch.Tensor
    ghostParticleBoundaryNormals: torch.Tensor


    sdf: callable
    bodyID: int = 0
    kind: BCType = BCType.constant
    # A dynamic body accelerates under the per-stage body load; of the
    # registered solvers only delta-SPH supplies one (rigidBody/loads.py).
    dynamic: bool = False
    # None uses the sampled particle and ghost arrays above. Other values
    # are opaque geometry descriptors owned by the boundary library.
    discretization: object | None = field(default=None, repr=False, compare=False, kw_only=True)
    # A prescribed body's analytic acceleration `(a_x, a_y, alpha)` as a
    # function `(t, like) -> (3,)` tensor of time, evaluated at every stage
    # (rigidBody/update.py `setBodyAccelerations`). None: no acceleration.
    prescribedAcceleration: object | None = field(default=None, repr=False, compare=False, kw_only=True)

    def requireSampledParticles(self):
        if self.discretization is not None:
            raise NotImplementedError('Non-particle body discretizations require the boundary element pipeline')


# A description is static: stage states share it, as they share particle kinds.
register_clone_handler('warpSPH.RigidBody', lambda value: isinstance(value, RigidBody),
                       lambda value, detach=False: value, is_buffer=False)


@dataclass(frozen=True, slots=True)
class SampledWallRows:
    """Row ownership of a roster's sampled walls, fixed with the roster.

    The wall rows of each sampled body (its `particleIndices`), body after body
    in roster order, with their paired ghost rows, the roster row that owns
    each, each roster body's number of wall rows (zero for element bodies), the
    rest positions relative to the centre, and the roster rows of the sampled
    bodies. `rigidBody.withRoster` builds it whenever a roster is set.
    """

    rows: torch.Tensor
    ghosts: torch.Tensor
    placed: torch.Tensor
    owners: torch.Tensor
    lengths: torch.Tensor
    rest: torch.Tensor
    bodies: torch.Tensor


register_clone_handler('warpSPH.SampledWallRows', lambda value: isinstance(value, SampledWallRows),
                       lambda value, detach=False: value, is_buffer=False)
