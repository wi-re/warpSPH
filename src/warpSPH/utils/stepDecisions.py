"""Device checks and host updates for an attempted integration step.

Capture records its checks for the existing replay read. The eager runner
joins fresh checks to its step read before publishing the result. A decision
may also carry an update that only runs after acceptance.
"""

import contextlib
from dataclasses import dataclass
from typing import Callable, List, Optional

import torch

__all__ = ['StepDecision', 'collectStepDecisions', 'pendingStepDecisions',
           'recordingStepDecisions', 'stepDecisionReadings']


@dataclass
class StepDecision:
    values: Optional[torch.Tensor]
    redo: Optional[Callable[[List[float]], bool]] = None
    apply: Optional[Callable[[List[float], object], None]] = None
    # Restore learned host state after the eager comparison of a first replay.
    hostState: Optional[Callable[[], Callable[[], None]]] = None


_COLLECTING = [None]


@contextlib.contextmanager
def collectStepDecisions(*, capturing=True, pending=None):
    previous = _COLLECTING[0]
    decisions = [] if pending is None else pending
    _COLLECTING[0] = (capturing, decisions)
    try:
        yield decisions
    finally:
        _COLLECTING[0] = previous


def recordingStepDecisions() -> Optional[list]:
    """The decision list during CUDA capture."""
    current = _COLLECTING[0]
    return current[1] if current is not None and current[0] else None


def pendingStepDecisions() -> Optional[list]:
    """The decisions owned by the current eager or captured attempt."""
    current = _COLLECTING[0]
    return current[1] if current is not None else None


def stepDecisionReadings(decisions, host):
    """Pair each decision with its slice of the packed host read."""
    offset = 0
    for decision in decisions:
        end = offset if decision.values is None else offset + decision.values.numel()
        yield decision, host[offset:end]
        offset = end
