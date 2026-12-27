"""Particle-to-element search for the state's non-particle rigid bodies.

The boundary adjacency (`warpSPHBoundaries.fluxbridge.BoundaryAdjacency`)
sits beside Core's particle adjacency and has its own search and lifetime: a
scheme calls `buildBoundaryAdjacency` in its search region and carries the
result to the next stage and step, where the search reuses each list until
its own validity check fails. Element positions come from the state's body
poses; nothing here keeps its own roster or pose.
"""

import torch
from warpSPHCore import DomainDescription
from warpSPHCore._backend import BACKEND
from warpSPHCore._models import DEFAULT_CAPACITY

from .transformation import getTransformationMatrix
from ..utils.stepDecisions import StepDecision, pendingStepDecisions, recordingStepDecisions

if BACKEND == 'warp':
    import warp as wp

__all__ = ['hasElementBodies', 'usesElementWalls', 'placeElementBodies', 'buildBoundaryAdjacency',
           'boundaryGraphKey', 'placeElementGroups']


def hasElementBodies(state) -> bool:
    return any(body.discretization is not None for body in getattr(state, 'rigidBodies', ()))


def usesElementWalls(state) -> bool:
    """An element-only roster owns the wall physics. Mixed rosters carry probes."""
    bodies = getattr(state, 'rigidBodies', ())
    return bool(bodies) and all(body.discretization is not None for body in bodies)


def _needsRebuild(values):
    from warpSPHBoundaries.fluxbridge import INVALID, STALE

    if any(int(value) & INVALID for value in values):
        raise ValueError('Invalid boundary search input: check the domain, element extents and live particle geometry')
    return any(int(value) & STALE for value in values)


def placeElementGroups(state, prior):
    """The prior's element groups placed at the state's poses, or new groups."""
    if BACKEND != 'warp':
        raise NotImplementedError('Element boundary bodies require the Warp runtime')
    from warpSPHBoundaries.fluxbridge import ElementGroups

    bodies = state.rigidBodies
    if prior is None:
        groups = ElementGroups(bodies, device=str(state.positions.device))
        if not tuple(groups):
            raise ValueError('The roster has no non-particle elements')
    else:
        if len(bodies) != len(prior.bodies) or any(
                body is not original for body, original in zip(bodies, prior.bodies)):
            raise ValueError('The rigid-body roster changed; prepare a new boundary adjacency')
        groups = prior.groups
    groups.update(torch.stack([getTransformationMatrix(pose) for pose in state.bodyPoses]))
    return groups


def placeElementBodies(state):
    """The state's element groups placed at its poses, as a boundary adjacency without lists.

    Setup checks the placed elements before any search. Passed as the first
    search's prior, its groups are reused and every list is built there.
    """
    groups = placeElementGroups(state, None)
    from warpSPHBoundaries.fluxbridge import BoundaryAdjacency

    status = torch.zeros(0, dtype=torch.int32, device=state.positions.device)
    return BoundaryAdjacency(tuple(state.rigidBodies), groups, {}, status)


def buildBoundaryAdjacency(state, domain: DomainDescription, priorAdjacency=None, *,
                           verletScale: float = 1.0, capacity=DEFAULT_CAPACITY,
                           orderingKey: int | None = None, searchSupports=None):
    """Build or reuse the particle-to-element lists of the state's element bodies.

    `priorAdjacency` is the boundary adjacency carried from the previous stage.
    Eagerly, the search reads the validity flags of its own lists once and
    rebuilds the stale ones; the lists' build status goes to the runner's step
    check. During CUDA-graph capture it keeps the lists and submits the flags
    as a `StepDecision`, so a stale list reruns the step eagerly.
    """
    groups = placeElementGroups(state, priorAdjacency)
    from warpSPHBoundaries.fluxbridge import STALE, BoundaryAdjacency, build_adjacency

    kinds = tuple(groups)
    positions = state.positions
    # A geometry-dependent margin must use the same placed groups as
    # the validity check, including during graph replay.
    if callable(searchSupports):
        searchSupports = searchSupports(groups)
    supports = state.supports if searchSupports is None else searchSupports
    before = {} if priorAdjacency is None else priorAdjacency.lists

    def validity():
        return torch.cat([before[kind].stale_flag(positions, supports, domain,
                                                  ordering_key=orderingKey) for kind in kinds])

    decisions = recordingStepDecisions()
    if decisions is not None:
        if not before or any(item._ordering_key != orderingKey for item in before.values()):
            raise RuntimeError('Prepare element lists and their row order before capture')
        if any(item.csr.numRows != positions.shape[0] for item in before.values()):
            raise RuntimeError('Prepare element lists for the captured particle rows')
        flags = validity()
        decisions.append(StepDecision(flags, redo=_needsRebuild))
        return BoundaryAdjacency(priorAdjacency.bodies, groups, before, flags)

    rebuild = set(kinds)
    if before:
        host = validity().tolist()          # the search's one host read, of its own flags
        _needsRebuild(host)                 # raises on invalid input
        rebuild = {kind for kind, flag in zip(kinds, host) if flag & STALE}

    lists = {kind: (build_adjacency(groups[kind], positions, supports, domain,
                                    verlet_scale=verletScale, capacity=capacity,
                                    prior=before.get(kind), ordering_key=orderingKey)
                    if kind in rebuild else before[kind])
             for kind in kinds}
    status = torch.cat([wp.to_torch(item.status) for item in lists.values()])
    pending = pendingStepDecisions()
    if pending is not None:
        pending.append(StepDecision(status, redo=_needsRebuild))
    bodies = tuple(state.rigidBodies) if priorAdjacency is None else priorAdjacency.bodies
    return BoundaryAdjacency(bodies, groups, lists, status)


def boundaryGraphKey(boundary, domain: DomainDescription, *, orderingKey: int | None = None):
    """Bind a capture to the element buffers, particle order and domain inputs."""
    from ..utils.cudaGraph import _adjacencyKey

    return (id(boundary.groups), orderingKey,
            tuple((id(item), item.status.ptr, _adjacencyKey(item.csr)) for item in boundary.lists.values()),
            domain.min.data_ptr(), domain.max.data_ptr(), domain.periodic.data_ptr())
