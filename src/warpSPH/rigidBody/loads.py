"""Force and torque on the state's planar rigid bodies.

Each right-hand-side evaluation of a scheme that supplies body loads owns one
`StageLoads`. It holds the load on every body, `(B, C, 3)`: force x, force y
and torque about each body's centre, for each `BodyLoadChannel`. Beside it,
every boundary primitive has the load applied to it directly. A sampled wall
row stores a force per channel, `(P, C, d)`; a particle has no torque of its
own. Operation modules add into their channel of the primitives they act on,
and `reduceStageLoads` sums the primitives by body into the body load.

The pressure and viscous channels measure what the fluid exerts on a body;
they never move it. The gravity channel holds a dynamic body's weight, the
only load `bodyRates` uses. The stage loads are a step return; nothing keeps
them between evaluations.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import torch

from .transformation import getTransformationMatrix

__all__ = ['BodyLoadChannel', 'StageLoads', 'newStageBodyLoads', 'newStageLoads', 'accumulateBodyLoads',
           'reduceStageLoads']


class BodyLoadChannel(IntEnum):
    """Index along the channel axis of a stage load."""

    pressure = 0
    viscous = 1
    gravity = 2


@dataclass(slots=True)
class StageLoads:
    """The loads of one right-hand-side evaluation.

    `bodies` is the `(B, C, 3)` load on each body. `wallRows` are the particle
    rows of every sampled body's wall samples, body after body in roster order,
    `wallBodies` their body rows, and `wallForces` the `(P, C, d)` force on
    each of them. Without sampled bodies the three wall fields are None.
    """

    bodies: torch.Tensor
    wallRows: Optional[torch.Tensor] = None
    wallBodies: Optional[torch.Tensor] = None
    wallForces: Optional[torch.Tensor] = None

    def clone(self):
        """A copy with its own tensors, as a replayed graph returns it."""
        return StageLoads(*(None if value is None else value.clone()
                            for value in (self.bodies, self.wallRows, self.wallBodies, self.wallForces)))


def newStageBodyLoads(state):
    """The zeroed `(B, C, 3)` load of one evaluation, or None without rigid bodies."""
    if getattr(state, 'bodyPoses', None) is None:
        return None
    return state.bodyPoses.new_zeros((state.bodyPoses.shape[0], len(BodyLoadChannel), 3))


def newStageLoads(state):
    """The zeroed `StageLoads` of one evaluation, or None without rigid bodies.

    The wall rows come from each sampled body's `particleIndices`. Their
    number is known from the shapes, so this reads nothing from the device.
    """
    bodies = newStageBodyLoads(state)
    if bodies is None:
        return None
    sampled = [(row, body) for row, body in enumerate(state.rigidBodies) if body.discretization is None]
    if not sampled:
        return StageLoads(bodies)
    rows = torch.cat([body.particleIndices for _, body in sampled])
    owners = torch.cat([torch.full((body.particleIndices.shape[0],), row, dtype=rows.dtype, device=rows.device)
                        for row, body in sampled])
    forces = bodies.new_zeros((rows.shape[0], len(BodyLoadChannel), state.positions.shape[1]))
    return StageLoads(bodies, rows, owners, forces)


def accumulateBodyLoads(loads, bodyRows, forces, levers):
    """Add signed forces on bodies to a caller-owned `(B, 3)` load array.

    Each row of `forces` is a world-space force on the solid. `levers` has
    the same shape `(N, 2)` and contains the vector from that body's centre
    to the application point, in the body's own chart. `bodyRows` maps
    contributions to the current body roster's row indices. A stage load passes
    its channel view, such as `bodyLoads[:, BodyLoadChannel.pressure]`.
    """
    if loads.ndim != 2 or loads.shape[1] != 3 or not loads.is_floating_point():
        raise ValueError('Body loads must be a floating array of shape (B, 3)')
    if bodyRows.ndim != 1 or bodyRows.dtype not in (torch.int32, torch.int64) or bodyRows.device != loads.device:
        raise ValueError('Body rows must be integer indices on the load device')
    if any(value.shape != (bodyRows.numel(), 2) or value.dtype != loads.dtype or value.device != loads.device
           for value in (forces, levers)):
        raise ValueError('Forces and levers must have shape (N, 2) and match the load dtype and device')
    torque = levers[:, 0] * forces[:, 1] - levers[:, 1] * forces[:, 0]
    loads[:, :2].index_add_(0, bodyRows, forces)
    loads[:, 2].index_add_(0, bodyRows, torque)


def reduceStageLoads(loads, state):
    """Add the wall-row forces of `loads` to their bodies' loads, per channel.

    A wall sample's lever is its rest position rotated by the body's stage
    pose: the vector from the body centre to the sample in the body's chart.
    """
    if loads is None or loads.wallForces is None:
        return loads
    levers = torch.cat([body.particlePositions @ getTransformationMatrix(state.bodyPoses[row])[:2, :2].T
                        for row, body in enumerate(state.rigidBodies) if body.discretization is None])
    for channel in BodyLoadChannel:
        accumulateBodyLoads(loads.bodies[:, channel], loads.wallBodies, loads.wallForces[:, channel], levers)
    return loads
