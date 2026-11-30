"""Particle-to-element adjacency for the state's non-particle rigid bodies.

The boundary adjacency (`warpSPHBoundaries.fluxbridge.BoundaryAdjacency`)
sits beside Core's particle adjacency and follows the same lifecycle: a
scheme prepares both in its search region, carries the result to the next
stage and step, and rebuilds when either is stale. Element positions come
from the state's body poses; nothing here keeps its own roster or pose.
"""

import torch
import warp as wp
from warpSPHCore import DomainDescription, deferVerletChecks
from warpSPHCore._models import DEFAULT_CAPACITY, AdjacencyList

from .transformation import getTransformationMatrix
from ..utils.stepDecisions import StepDecision, pendingStepDecisions, recordingStepDecisions

__all__ = ['hasElementBodies', 'prepareBoundaryAdjacency', 'boundaryGraphKey']


def hasElementBodies(state) -> bool:
    return any(body.discretization is not None for body in getattr(state, 'rigidBodies', ()))


def _needsRebuild(values):
    from warpSPHBoundaries.fluxbridge import INVALID, STALE

    if any(int(value) & INVALID for value in values):
        raise ValueError('Invalid boundary search input: check the domain, element extents and live particle geometry')
    return any(int(value) & STALE for value in values)


def _groups(state, prior):
    """The prior's element groups placed at the state's poses, or new groups."""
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


def prepareBoundaryAdjacency(state, domain: DomainDescription, particleSearch, prior=None, *,
                             verletScale: float = 1.0, capacity=DEFAULT_CAPACITY,
                             orderingKey: int | None = None):
    """Return the stage's particle adjacency and boundary adjacency.

    `particleSearch(forceRebuild=...)` is the scheme's existing Core search
    for this stage and `prior` the boundary adjacency it carried over.
    Eager reuse folds the element flags into the particle list's usual
    validity read. Graph capture keeps the lists and defers the decision.
    The runner checks the lists' build status with its step read.
    """
    from warpSPHBoundaries.fluxbridge import STALE, BoundaryAdjacency, build_adjacency

    groups = _groups(state, prior)
    kinds = tuple(groups)
    positions, supports = state.positions, state.supports
    before = {} if prior is None else prior.lists
    decisions = recordingStepDecisions()
    if decisions is not None:
        if not before or any(item._ordering_key != orderingKey for item in before.values()):
            raise RuntimeError('Prepare element lists and their row order before capture')
        if any(item.csr.numRows != positions.shape[0] for item in before.values()):
            raise RuntimeError('Prepare element lists for the captured particle rows')
        particle = particleSearch(forceRebuild=False)
        flags = torch.cat([before[kind].stale_flag(positions, supports, domain,
                                                  ordering_key=orderingKey) for kind in kinds])
        decisions.append(StepDecision(flags, redo=_needsRebuild))
        return particle, BoundaryAdjacency(prior.bodies, groups, before, flags)

    with deferVerletChecks() as particleFlags:
        particle: AdjacencyList = particleSearch(forceRebuild=False)
    rebuild = set(kinds)
    if particleFlags:
        elementFlags = [before[kind].stale_flag(positions, supports, domain,
                                                 ordering_key=orderingKey) for kind in before]
        flags = torch.cat([*(flag.reshape(1) for flag in particleFlags), *elementFlags])
        host = flags.tolist()
        particleCount = len(particleFlags)
        elementHost = host[particleCount:]
        _needsRebuild(elementHost)
        if any(host[:particleCount]):
            particle = particleSearch(forceRebuild=True)
        if before:
            rebuild = {kind for kind, flag in zip(before, elementHost) if int(flag) & STALE}

    lists = {kind: (build_adjacency(groups[kind], positions, supports, domain,
                                    verlet_scale=verletScale, capacity=capacity,
                                    prior=before.get(kind), ordering_key=orderingKey)
                    if kind in rebuild else before[kind])
             for kind in kinds}
    status = torch.cat([wp.to_torch(item.status) for item in lists.values()])
    pending = pendingStepDecisions()
    if pending is not None:
        pending.append(StepDecision(status, redo=_needsRebuild))
    bodies = tuple(state.rigidBodies) if prior is None else prior.bodies
    return particle, BoundaryAdjacency(bodies, groups, lists, status)


def boundaryGraphKey(boundary, domain: DomainDescription, *, orderingKey: int | None = None):
    """Bind a capture to the element buffers, particle order and domain inputs."""
    from ..utils.cudaGraph import _adjacencyKey

    return (id(boundary.groups), orderingKey,
            tuple((item.status.ptr, _adjacencyKey(item.csr)) for item in boundary.lists.values()),
            domain.min.data_ptr(), domain.max.data_ptr(), domain.periodic.data_ptr())
