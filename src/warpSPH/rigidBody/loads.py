"""Force and torque on the state's planar rigid bodies.

Each right-hand-side evaluation of a scheme that supplies body loads owns one
`(B, C, 3)` stage load: force x, force y and torque about each body's centre,
for each `BodyLoadChannel`. Operation modules add into their channel and
`bodyRates` turns the load into the accelerations of dynamic bodies. The load
is a step return; nothing keeps it between evaluations.
"""

from enum import IntEnum

import torch

__all__ = ['BodyLoadChannel', 'newStageBodyLoads', 'accumulateBodyLoads']


class BodyLoadChannel(IntEnum):
    """Index along the channel axis of a stage load."""

    pressure = 0
    viscous = 1
    gravity = 2


def newStageBodyLoads(state):
    """The zeroed `(B, C, 3)` load of one evaluation, or None without rigid bodies."""
    if getattr(state, 'bodyPoses', None) is None:
        return None
    return state.bodyPoses.new_zeros((state.bodyPoses.shape[0], len(BodyLoadChannel), 3))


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
