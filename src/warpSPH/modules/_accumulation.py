"""Wide row sums for signed pressure and diffusion residuals.

Pair physics and stored outputs retain the configured precision. Only local
and lane-tree accumulation use float64, on both CPU and accelerator paths.
"""
from typing import Any
import warp as wp
from warp.types import vector
from warpSPHCore.type_config import scalar_t


@wp.func
def wide(value: wp.float32):
    return wp.float64(value)


@wp.func
def wide(value: wp.float64):
    return value


@wp.func
def wide(value: vector(length=Any, dtype=scalar_t)):
    result = wp.vector(wp.float64(0.0), length=value.length, dtype=wp.float64)
    for c in range(value.length):
        result[c] = wp.float64(value[c])
    return result


@wp.func
def stored(value: wp.float64):
    return scalar_t(value)


@wp.func
def stored(value: vector(length=Any, dtype=wp.float64)):
    result = wp.vector(scalar_t(0.0), length=value.length, dtype=scalar_t)
    for c in range(value.length):
        result[c] = scalar_t(value[c])
    return result
