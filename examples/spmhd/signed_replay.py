"""Streaming signed reductions for CPU-side restored replay observations."""

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt

import numpy as np


def inner(a, b):
    return float(np.einsum('i,i->', np.ravel(a), np.ravel(b), dtype=np.float64))


@dataclass
class SignedField:
    samples: int = 0
    positive: int = 0
    negative: int = 0
    total: float = 0.
    absolute: float = 0.
    squared: float = 0.
    referenceSquared: float = 0.
    projection: float = 0.

    def add(self, actual, reference, period=None):
        delta = np.subtract(actual, reference, dtype=np.float64)
        if period is not None:
            delta = delta - period * np.rint(delta / period)
        self.samples += delta.size
        self.positive += int(np.count_nonzero(delta > 0.))
        self.negative += int(np.count_nonzero(delta < 0.))
        self.total += float(np.sum(delta, dtype=np.float64))
        self.absolute += float(np.sum(abs(delta), dtype=np.float64))
        self.squared += inner(delta, delta)
        self.referenceSquared += inner(reference, reference)
        self.projection += inner(reference, delta)

    def summary(self):
        signedMean = self.total / self.samples
        mae = self.absolute / self.samples
        scale = sqrt(self.referenceSquared / self.samples)
        return dict(samples=self.samples, rms=sqrt(self.squared / self.samples),
                    signedMean=signedMean, mae=mae, referenceRMS=scale,
                    normalizedMean=signedMean / scale if scale else None,
                    normalizedMAE=mae / scale if scale else None,
                    signedCounts=dict(positive=self.positive, negative=self.negative,
                                      zero=self.samples-self.positive-self.negative),
                    multiplicativeBias=self.projection / self.referenceSquared if scale else None)


class SignedReplay:
    """Reduce one accepted replay row at a time without retaining its fields."""

    def __init__(self, periods):
        self.periods = periods
        self.phases = {key: dict(firstStep=None, lastStep=None, steps=0, fields=defaultdict(SignedField))
                       for key in ('initialization', 'bootstrap', 'physical')}

    def add(self, step, actual, reference):
        key = ('initialization', 'bootstrap')[step] if step < 2 else 'physical'
        phase = self.phases[key]
        if phase['steps'] == 0:
            phase['firstStep'] = step
        phase['lastStep'] = step
        phase['steps'] += 1
        for field, values in reference.items():
            phase['fields'][field].add(actual[field], values, self.periods.get(field))

    def summary(self):
        return dict(
            error='actual minus reference, using a signed minimum image for periodic positions',
            normalization='phase reference RMS, null for zero reference RMS',
            multiplicativeBias='sum(reference * error) / sum(reference ** 2), null for zero reference norm',
            phases={key: {**phase, 'fields': {k: f.summary() for k, f in phase['fields'].items()}}
                    for key, phase in self.phases.items()},
        )
