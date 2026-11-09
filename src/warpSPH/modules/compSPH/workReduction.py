"""Reduce compatible pair work without materializing per-edge velocity gathers.

One thread per CSR row visits edges in order, as torch.segment_reduce does.
The Torch path retains automatic differentiation when inputs need a tape.
"""
from ...utils.adjacency import cooRows
import torch
from warpSPHCore import get_torch_precision
from ...math.scatter import segment_sum
from warpSPHCore.radiusSearch import ChunkedAdjacency, ChunkedPairField









def _reduceChunkedPairWork(adjacency, velocity, work):
    communication = adjacency.communication
    if communication is None:
        return _reduceChunkedLocal(adjacency, velocity, work)
    communication.assertReplicated('compatible:half-velocity', dict(velocity=velocity))
    out = communication.localPhase('compatible:reduce-local-W', lambda: _reduceChunkedLocal(adjacency, velocity, work))
    communication.exchangeParticleOutputs(adjacency, (out,), tag='compatible:reduce-owned-W')
    return out


def _reduceChunkedLocal(adjacency, velocity, work):
    if not isinstance(work, ChunkedPairField):
        raise TypeError('Chunked compatible reduction requires a ChunkedPairField; no flat pair fallback exists.')
    from ...native import backend
    work.validate(adjacency,backend=backend())
    tensors = (velocity, *work.buffers)
    if any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in tensors):
        raise NotImplementedError('Chunked compatible reduction does not support AD.')
    if (velocity.shape != (adjacency.numRows, *work.trailingShape) or velocity.ndim != 2
        or adjacency.numRows != adjacency.numCols or adjacency.queryPositions is not adjacency.referencePositions
        or (adjacency.plan.numOwners != 1 and adjacency.communication is None)
        or velocity.device != adjacency.queryPositions.device or velocity.dtype != get_torch_precision()
        or work.dtype != velocity.dtype):
        raise ValueError('Chunked compatible reduction needs complete self rows and matching velocity/work layouts.')
    if velocity.is_cuda and torch.cuda.is_current_stream_capturing():
        raise NotImplementedError('Chunked compatible reduction does not support capture.')
    if backend() == 'native':
        from .native.nt_workReduction import reduce_rows
        out = torch.empty(len(velocity), dtype=velocity.dtype, device=velocity.device)
        for chunk, buffer in zip(adjacency, work.buffers):
            m = chunk.metadata
            out[m.rowStart:m.rowStop] = reduce_rows(chunk.adjacency, velocity, buffer, m.rowStart)
        return out
    out = torch.empty(len(velocity), dtype=velocity.dtype, device=velocity.device)
    import warp as wp
    from warpSPHCore.autograd.stream import torchWarpStream
    from ._warp_workReduction import _chunkPairWorkRows
    w = lambda t: wp.from_torch(t.contiguous())
    with torchWarpStream(velocity.device):
        v, output = w(velocity), w(out)
        for chunk, buffer in zip(adjacency, work.buffers):
            a, m = chunk.adjacency, chunk.metadata
            wp.launch(_chunkPairWorkRows, dim=m.rowCount, device=wp.device_from_torch(out.device),
                      inputs=[v, w(buffer), w(a.numNeighbors), w(a.edgeOffsets), w(a.paddedJ), m.rowStart, output])
    return out


def reducePairWork(adjacency, velocity, work):
    """sum_j (v_j-v_i).work_ij over live edges only, including empty rows."""
    if isinstance(adjacency, ChunkedAdjacency):
        return _reduceChunkedPairWork(adjacency, velocity, work)
    from ...native import backend
    if backend() == 'native':
        from .native.nt_workReduction import reduce_rows
        return reduce_rows(adjacency, velocity, work)
    if (velocity.requires_grad or work.requires_grad or velocity.shape[0] == 0
            or velocity.dtype != get_torch_precision() or not hasattr(adjacency, 'edgeOffsets')
            or adjacency.numNeighbors.dtype != torch.int32):
        count = getattr(adjacency, 'numEdges', work.shape[0])
        i, j = cooRows(adjacency)[:count], adjacency.paddedJ[:count]
        return segment_sum(torch.einsum('ij,ij->i', velocity[j] - velocity[i], work[:count]), adjacency.numNeighbors)
    out = torch.empty(velocity.shape[0], dtype=velocity.dtype, device=velocity.device)
    import warp as wp
    from warpSPHCore.autograd.stream import torchWarpStream
    from ._warp_workReduction import _pairWorkRows
    w = lambda t: wp.from_torch(t.contiguous())
    with torchWarpStream(velocity.device):
        wp.launch(_pairWorkRows, dim=len(out), device=wp.device_from_torch(out.device),
                  inputs=[w(velocity), w(work), w(adjacency.numNeighbors), w(adjacency.edgeOffsets),
                          w(adjacency.paddedJ), w(out)])
    return out




def reduceReferenceEntropyWork(adjacency, velocity, work, entropy):
    """Pinned native entropy weighting used by the paper-matching control.

    Preserve its strict thresholds and common-gamma contract. This is not the
    default CRK entropy policy (which has different thresholds).
    """
    from ...native import backend
    if backend() == 'native':
        if isinstance(adjacency, ChunkedAdjacency):
            raise NotImplementedError('Chunked reference entropy work is not supported')
        from .native.nt_workReduction import reduce_rows
        return reduce_rows(adjacency, velocity, work, entropy=entropy)
    tiny = torch.finfo(velocity.dtype).tiny
    if (any(t.requires_grad for t in (velocity, work, entropy)) or len(velocity) == 0
            or velocity.dtype != get_torch_precision() or not hasattr(adjacency, 'edgeOffsets')
            or adjacency.numNeighbors.dtype != torch.int32):
        count = getattr(adjacency, 'numEdges', work.shape[0])
        i, j = cooRows(adjacency)[:count], adjacency.paddedJ[:count]
        dot = torch.einsum('ij,ij->i', velocity[j] - velocity[i], work[:count])
        si, sj = entropy[i], entropy[j]
        fraction = torch.where(dot > 0., sj.abs(), si.abs()) / (si.abs() + sj.abs()).clamp_min(tiny)
        fraction = torch.where((dot.abs() > 1.e-15) & ((si - sj).abs() > 1.e-15), fraction, .5)
        return segment_sum(fraction * dot, adjacency.numNeighbors)
    out = torch.empty(len(velocity), dtype=velocity.dtype, device=velocity.device)
    import warp as wp
    from warpSPHCore.autograd.stream import torchWarpStream
    from ._warp_workReduction import _referenceEntropyRows
    w = lambda t: wp.from_torch(t.contiguous())
    with torchWarpStream(velocity.device):
        wp.launch(_referenceEntropyRows, dim=len(out), device=wp.device_from_torch(out.device),
                  inputs=[w(velocity), w(work), w(entropy), tiny, w(adjacency.numNeighbors),
                          w(adjacency.edgeOffsets), w(adjacency.paddedJ), w(out)])
    return out


def __getattr__(name):
    if name not in ('_pairDot', '_pairWorkRows', '_chunkPairWorkRows', '_referenceEntropyRows'):
        raise AttributeError(name)
    from . import _warp_workReduction
    return getattr(_warp_workReduction, name)
