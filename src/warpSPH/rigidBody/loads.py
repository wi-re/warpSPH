"""Force and torque on the state's planar rigid bodies.

Each right-hand-side evaluation of a scheme that supplies body loads owns one
`StageLoads`. It holds the load on every body, `(B, C, 3)`: force x, force y
and torque about each body's centre, for each `BodyLoadChannel` (the planar
packing of a force with `d` components and a torque), and `(B, C)` coverage
`measured`: whether some operation evaluated that body's force in the channel. An
unmeasured zero is not a load. Beside them, a sampled wall row has the force
applied to it directly, `(P, d)` per channel an operation measures; a
particle has no torque of its own. Row ownership is the roster's
`SampledWallRows`, fixed when the roster is set (`withRoster`). An element
of a non-particle body has its own force and torque about its body's
centre when evaluated, per discretization and channel, in the element order
of the boundary adjacency's groups. `reduceStageLoads` sums the rows and the
elements of each body in roster order.

An operation that cannot evaluate its reaction leaves its channel unmeasured
rather than rejecting the fluid solve. The pressure and viscous channels
measure what the fluid exerts on a body; they never move it. The gravity
channel holds a dynamic body's weight, the only load `bodyRates` uses. The
stage loads are a step return; nothing keeps them between evaluations.
"""

from dataclasses import dataclass, field
from enum import IntEnum

import torch
from warpSPHCore._backend import BACKEND

from ..math.scatter import segment_sum

if BACKEND == 'warp':
    import warp as wp
    from warpSPHCore.autograd.stream import torchWarpStream
    from warpSPHCore.mfm.wp_multigrid import _segmentSum_Kernel

__all__ = ['BodyLoadChannel', 'StageLoads', 'newStageBodyLoads', 'newStageLoads', 'wallForces',
           'elementLoads', 'accumulateBodyLoads', 'reduceStageLoads']


class BodyLoadChannel(IntEnum):
    """Index along the channel axis of a stage load."""

    pressure = 0
    viscous = 1
    gravity = 2


@dataclass(slots=True)
class StageLoads:
    """The loads of one right-hand-side evaluation.

    `bodies` is the `(B, C, 3)` load on each body and `measured` its `(B, C)`
    coverage. `walls` maps each channel an operation measured on sampled wall
    rows to their `(P, d)` forces, in the order of the roster's
    `SampledWallRows`. `elements` maps each channel an operation measured on
    elements to a `{discretization: (E, components)}` load per element: force
    x and y, and torque about its body's centre if a third component is present.
    The body packing keeps the torque slot for every channel.
    """

    bodies: torch.Tensor
    measured: torch.Tensor
    walls: dict = field(default_factory=dict)
    elements: dict = field(default_factory=dict)

    def clone(self):
        """A copy with its own tensors, as a replayed graph returns it."""
        return StageLoads(self.bodies.clone(), self.measured.clone(),
                          {channel: forces.clone() for channel, forces in self.walls.items()},
                          {channel: {kind: value.clone() for kind, value in loads.items()}
                           for channel, loads in self.elements.items()})


def newStageBodyLoads(state):
    """The zeroed `(B, C, 3)` load of one evaluation, or None without rigid bodies."""
    if getattr(state, 'bodyPoses', None) is None:
        return None
    return state.bodyPoses.new_zeros((state.bodyPoses.shape[0], len(BodyLoadChannel), 3))


def newStageLoads(state):
    """The zeroed `StageLoads` of one evaluation, or None without rigid bodies.

    The roster's `SampledWallRows` must describe the current roster: a roster
    set without `withRoster` is rejected.
    """
    bodies = newStageBodyLoads(state)
    if bodies is None:
        return None
    ownership = getattr(state, 'sampledWallRows', None)
    if ownership is None or ownership.lengths.shape[0] != len(state.rigidBodies):
        raise ValueError('The rigid-body roster has no matching row ownership; set it with rigidBody.withRoster')
    return StageLoads(bodies, torch.zeros(bodies.shape[:2], dtype=torch.bool, device=bodies.device))


def wallForces(loads, state, channel):
    """The `(P, d)` wall-row forces of `channel`, zero on first use; marks the
    sampled bodies' channel measured."""
    if channel not in loads.walls:
        ownership = state.sampledWallRows
        loads.walls[channel] = loads.bodies.new_zeros((ownership.rows.shape[0], state.positions.shape[1]))
        # A scalar fill on the device; an assigned Python value would be copied from the host.
        loads.measured[:, channel].index_fill_(0, ownership.bodies, True)
    return loads.walls[channel]


def elementLoads(loads, boundary, channel, *, includeTorque=True):
    """The element loads of `channel`, zero on first use, with two force
    components and optionally a torque. Marks each element body's force measured.

    `boundary` is the stage's `BoundaryAdjacency`; its groups fix the element
    order and each body's element count.
    """
    if channel not in loads.elements:
        if BACKEND != 'warp':
            raise NotImplementedError('Element body loads require the Warp runtime')
        sections = {}
        components = 3 if includeTorque else 2
        for kind in boundary.lists:
            group = boundary.groups[kind]
            sections[kind] = loads.bodies.new_zeros((len(group), components))
            # Empty runs belong to sampled bodies or other discretizations.
            offsets = wp.to_torch(group.body_offsets)
            loads.measured[:, channel] |= offsets[1:] > offsets[:-1]
        loads.elements[channel] = sections
    return loads.elements[channel]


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


def reduceStageLoads(loads, state, boundary=None):
    """Add each body's wall-row and element loads to its load, per measured channel.

    A wall sample's lever is its rest position rotated by its body's stage
    pose: the vector from the body centre to the sample in the body's chart.
    A third element-load component is torque about the body's centre.
    The sampled reducer and Core's Warp reducer add in row order, so
    the reduction is the same in every run and in a replayed graph. Element
    loads accumulated with atomics carry their own summation order.
    `boundary` is the stage's `BoundaryAdjacency` when elements were measured.
    """
    if loads is None:
        return loads
    if loads.elements:
        if BACKEND != 'warp':
            raise NotImplementedError('Element body loads require the Warp runtime')
        for channel, sections in loads.elements.items():
            for kind, values in sections.items():
                group = boundary.groups[kind]
                offsets = group.body_offsets
                target = wp.from_torch(loads.bodies[:, channel, :values.shape[1]])
                with torchWarpStream(group.device):
                    wp.launch(_segmentSum_Kernel, dim=target.shape,
                              inputs=[group.element_indices, offsets[:-1], offsets[1:], wp.from_torch(values)],
                              outputs=[target], device=group.device)
    if not loads.walls:
        return loads
    ownership = state.sampledWallRows
    angle = state.bodyPoses[ownership.owners, 2]
    cosine, sine = torch.cos(angle), torch.sin(angle)
    rest = ownership.rest
    lever = torch.stack((cosine * rest[:, 0] - sine * rest[:, 1], sine * rest[:, 0] + cosine * rest[:, 1]), dim=1)
    for channel, forces in loads.walls.items():
        torque = lever[:, 0] * forces[:, 1] - lever[:, 1] * forces[:, 0]
        loads.bodies[:, channel, :2] += segment_sum(forces, ownership.lengths)
        loads.bodies[:, channel, 2] += segment_sum(torque, ownership.lengths)
    return loads
