"""Reference Morton key kernel; host layout operations live in layout.py."""
from typing import Any
import warp as wp
from warp.types import vector
from warpSPHCore import scalar_t
from warpSPHCore.radiusSearch.compactHash.morton import computeZOrderIndex64

@wp.kernel
def _morton(positions: wp.array(dtype=vector(length=Any, dtype=scalar_t)),
            lower: wp.array(dtype=scalar_t), upper: wp.array(dtype=scalar_t),
            periodic: wp.array(dtype=wp.bool),
            dim: wp.int32, bits: wp.int32, keys: wp.array(dtype=wp.int64)):
    i = wp.tid()
    cell = wp.vec3i(0)
    resolution = wp.int32(1) << bits
    for d in range(dim):
        unit = (positions[i][d] - lower[d]) / (upper[d] - lower[d])
        if periodic[d]:
            unit = unit - wp.floor(unit)
        cell[d] = wp.clamp(wp.int32(wp.floor(unit * scalar_t(resolution))), 0, resolution-1)
    keys[i] = computeZOrderIndex64(cell)

