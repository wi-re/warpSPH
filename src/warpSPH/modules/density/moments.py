"""Fused mass density and support derivative over a Core neighbor range."""

from typing import Any

import warp as wp

from warpSPHCore.dataTypes import domainData
from warpSPHCore.type_config import index_t, offset_t, scalar_t


@wp.func
def gatherDensityMoments(
    evaluatePair: wp.Function,
    begin: offset_t, count: int, indices: wp.array(dtype=index_t),
    i: int, xi: Any, support: Any, positions: Any, masses: wp.array(dtype=scalar_t),
    values: Any, domain: domainData, kernel: Any,
    rho: scalar_t, derivative: scalar_t, auxiliary: Any,
):
    """Accumulate (rho, d rho/dh, auxiliary moments) in neighbor order.

    The pair evaluator supplies its reference mass, W, dW/dh and any
    other contributions for the same interaction. The initial moments
    may include an explicit self term or a preceding Core grid cell.
    """
    for edge in range(count):
        mass, value, supportDerivative, other = evaluatePair(
            i, indices[begin + offset_t(edge)], xi, support, positions, masses, values, domain, kernel)
        rho += mass * value
        derivative += mass * supportDerivative
        auxiliary += other
    return rho, derivative, auxiliary
