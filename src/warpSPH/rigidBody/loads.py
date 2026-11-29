"""Accumulate physical force and torque on the frontend's planar rigid bodies."""

import torch


def accumulateBodyLoads(loads, bodyRows, forces, levers):
    """Add signed forces on bodies to a caller-owned `(B, 3)` load array.

    Each row of `forces` is a world-space force on the solid. `levers` has
    the same shape `(N, 2)` and contains the vector from that body's centre
    to the application point, using the image selected by the interaction.
    `bodyRows` maps contributions to the current body roster's row indices.
    The caller zeros the accumulator for a new stage or step and may pass a
    view such as `stepLoads[:, 0]` for a single force component.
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
