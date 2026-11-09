"""Warp reference kernels for compatible pair-work reduction."""
import warp as wp
from warpSPHCore import scalar_t, index_t, offset_t

@wp.func
def _pairDot(velocity: wp.array2d(dtype=scalar_t), work: wp.array2d(dtype=scalar_t),
             i: int, j: int, at: offset_t):
    dot = scalar_t(0.)
    for axis in range(velocity.shape[1]):
        dot += (velocity[j, axis] - velocity[i, axis]) * work[at, axis]
    return dot


@wp.kernel
def _pairWorkRows(velocity: wp.array2d(dtype=scalar_t), work: wp.array2d(dtype=scalar_t),
                  counts: wp.array(dtype=wp.int32), offsets: wp.array(dtype=offset_t),
                  neighbors: wp.array(dtype=index_t), output: wp.array(dtype=scalar_t)):
    i = wp.tid()
    total = scalar_t(0.)
    for edge in range(counts[i]):
        at = offsets[i] + offset_t(edge)
        j = wp.int32(neighbors[at])
        total += _pairDot(velocity, work, i, j, at)
    output[i] = total


@wp.kernel
def _chunkPairWorkRows(velocity: wp.array2d(dtype=scalar_t), work: wp.array2d(dtype=scalar_t),
                      counts: wp.array(dtype=wp.int32), offsets: wp.array(dtype=offset_t),
                      neighbors: wp.array(dtype=index_t), rowStart: wp.int32,
                      output: wp.array(dtype=scalar_t)):
    local = wp.tid()
    total = scalar_t(0.)
    for edge in range(counts[local]):
        at = offsets[local] + offset_t(edge)
        j = wp.int32(neighbors[at])
        total += _pairDot(velocity, work, local + rowStart, j, at)
    output[local + rowStart] = total


@wp.kernel
def _referenceEntropyRows(velocity: wp.array2d(dtype=scalar_t), work: wp.array2d(dtype=scalar_t),
                  entropy: wp.array(dtype=scalar_t), tiny: scalar_t,
                  counts: wp.array(dtype=wp.int32), offsets: wp.array(dtype=offset_t),
                  neighbors: wp.array(dtype=index_t), output: wp.array(dtype=scalar_t)):
    i = wp.tid()
    total = scalar_t(0.)
    si = entropy[i]
    for edge in range(counts[i]):
        at = offsets[i] + offset_t(edge)
        j = wp.int32(neighbors[at])
        sj = entropy[j]
        dot = _pairDot(velocity, work, i, j, at)
        fraction = scalar_t(.5)
        if wp.abs(dot) > scalar_t(1.e-15) and wp.abs(si - sj) > scalar_t(1.e-15):
            numerator = wp.abs(sj) if dot > scalar_t(0.) else wp.abs(si)
            fraction = numerator / wp.max(wp.abs(si) + wp.abs(sj), tiny)
        total += fraction * dot
    output[i] = total

