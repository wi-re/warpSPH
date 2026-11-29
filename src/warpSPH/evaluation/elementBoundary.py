"""Scheme-facing preparation and dispatch for non-particle rigid bodies."""

from dataclasses import dataclass

import torch
import warp as wp
from warpSPHCore import deferVerletChecks
from warpSPHCore._models import DEFAULT_CAPACITY

from ..rigidBody.transformation import getTransformationMatrix
from ..utils.stepDecisions import StepDecision, pendingStepDecisions, recordingStepDecisions


@dataclass(frozen=True, slots=True)
class ElementStage:
    """The current particle rows and their prepared element interactions."""

    adjacencies: dict
    positions: torch.Tensor
    supports: torch.Tensor
    domain: object
    flags: torch.Tensor

    def evaluate(self, operation, *, inputs=(), outputs=()):
        from warpSPHBoundaries.fluxbridge import evaluate

        evaluate(self.adjacencies, self.positions, self.supports, self.domain,
                 operation=operation, status=self.flags.amax().reshape(1),
                 inputs=inputs, outputs=outputs)


def _bodyVelocity(body, like):
    linear = torch.as_tensor(body.linearVelocity, dtype=like.dtype, device=like.device).reshape(2)
    angular = torch.as_tensor(body.angularVelocity, dtype=like.dtype, device=like.device).reshape(1)
    return torch.cat((linear, angular))


def _needsRebuild(values):
    from warpSPHBoundaries.fluxbridge import INVALID, STALE

    if any(int(value) & INVALID for value in values):
        raise ValueError('Invalid boundary search input: check the domain, element extents and live particle geometry')
    return any(int(value) & STALE for value in values)


class ElementBoundary:
    """Own the element lists alongside a scheme's existing particle search.

    Refresh poses from the accepted roster before stage evaluation, outside
    graph capture. The refresh also fills `bodyVelocities`, the roster's
    `(B, 3)` `(v_x, v_y, omega)` at a fixed address. The caller uses
    graphKey() in its existing graph key.
    """

    def __init__(self, bodies, *, device):
        from warpSPHBoundaries.fluxbridge import ElementGroups

        if isinstance(device, torch.device):
            device = str(device)
        self.groups = ElementGroups(bodies, device=device)
        if not tuple(self.groups):
            raise ValueError('ElementBoundary needs at least one non-particle element')
        self._bodies = tuple(bodies)
        self._descriptors = tuple(body.discretization for body in bodies)
        self._adjacencies = {}
        self._orderingKey = None
        self.bodyVelocities = None
        self.updatePoses(bodies)

    def updatePoses(self, bodies):
        if len(bodies) != len(self._bodies) or any(
            body is not original or body.discretization is not descriptor
            for body, original, descriptor in zip(bodies, self._bodies, self._descriptors)
        ):
            raise ValueError('The rigid-body roster or its discretizations changed; prepare new element groups')
        transforms = torch.stack([getTransformationMatrix(body) for body in bodies])
        self.groups.update(transforms)
        velocities = torch.stack([_bodyVelocity(body, transforms) for body in bodies])
        if self.bodyVelocities is None:
            # (v_x, v_y, omega) per roster row, at a fixed address for replay.
            self.bodyVelocities = velocities
        else:
            self.bodyVelocities.copy_(velocities)

    def graphKey(self, domain, *, orderingKey=None):
        """Bind capture to its element buffers, particle order and domain inputs."""
        from ..utils.cudaGraph import _adjacencyKey

        return (id(self.groups), orderingKey,
                tuple((item.status.ptr, _adjacencyKey(item.csr)) for item in self._adjacencies.values()),
                domain.min.data_ptr(), domain.max.data_ptr(), domain.periodic.data_ptr())

    def prepareStage(self, state, domain, particleSearch, *, verletScale=1.0,
                     capacity=DEFAULT_CAPACITY, orderingKey=None):
        """Return the particle list and the stage's independent element view.

        particleSearch(forceRebuild=...) is the scheme's existing Core
        search for this stage. Eager reuse folds element flags into its
        usual validity read. Capture keeps the lists and defers the decision.
        The eager runner checks build status with its step read.
        Standalone callers can check ElementStage.flags at acceptance.
        """
        from warpSPHBoundaries.fluxbridge import STALE, build_adjacency

        kinds = tuple(self.groups)
        positions, supports = state.positions, state.supports
        before = self._adjacencies
        decisions = recordingStepDecisions()
        if decisions is not None:
            if not before or orderingKey != self._orderingKey:
                raise RuntimeError('Prepare element lists and their row order before capture')
            if any(item.csr.numRows != positions.shape[0] for item in before.values()):
                raise RuntimeError('Prepare element lists for the captured particle rows')
            particle = particleSearch(forceRebuild=False)
            flags = torch.cat([before[kind].stale_flag(positions, supports, domain,
                                                      ordering_key=orderingKey) for kind in kinds])
            decisions.append(StepDecision(flags, redo=_needsRebuild))
            return particle, ElementStage(before, positions, supports, domain, flags)

        with deferVerletChecks() as particleFlags:
            particle = particleSearch(forceRebuild=False)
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

        after = {}
        for kind in kinds:
            after[kind] = (build_adjacency(
                self.groups[kind], positions, supports, domain, verlet_scale=verletScale,
                capacity=capacity, prior=before.get(kind), ordering_key=orderingKey,
            ) if kind in rebuild else before[kind])
        self._adjacencies, self._orderingKey = after, orderingKey
        status = torch.cat([wp.to_torch(item.status) for item in after.values()])
        pending = pendingStepDecisions()
        if pending is not None:
            pending.append(StepDecision(status, redo=_needsRebuild))
        return particle, ElementStage(after, positions, supports, domain, status)
