"""Native reduction of retained pair work, including entropy controls."""
import torch
from warpSPHCore.native._checks import check_execution


def reduce_rows(adjacency, velocity, work, row_start=0, entropy=None):
    check_execution(velocity, work, entropy,allow_reverse=True,allow_forward=True)
    rows = getattr(adjacency, 'numRows', len(adjacency.numNeighbors))
    columns = getattr(adjacency, 'numCols', len(velocity))
    if rows + row_start > len(velocity) or columns != len(velocity):
        raise ValueError('Compatible work requires self-population rows')
    counts = adjacency.numNeighbors
    offsets = getattr(adjacency, 'edgeOffsets', None)
    if offsets is None:
        # Legacy segmented/COO callers supply lengths alone. Construct the CSR
        # prefix in int64 on device; ordinary CSR/owned-row calls do no scan.
        if len(velocity) > torch.iinfo(torch.int32).max:
            raise NotImplementedError('Legacy segmented work requires int32 per-row counts')
        wide = counts.to(torch.int64)
        offsets = wide.cumsum(0) - wide
        counts = counts.to(torch.int32)
    inputs = [velocity.contiguous(), work.contiguous(), counts, offsets,
              adjacency.paddedJ, None if entropy is None else entropy.contiguous()]
    from .nt_workReduction_ad import apply
    return apply(inputs,row_start)
