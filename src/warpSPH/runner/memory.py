"""Occasional allocator summaries; never poll these from step progress.

Even scalar Torch memory helpers flatten the full allocator history, including
retired CUDA graph pools. Read the aggregate counters from the nested snapshot
instead. Constructing that snapshot still has a cost, so keep it out of the
per-step display path.
"""

import torch


def cudaMemorySummary(device=None):
    """Allocated/reserved and peak bytes from one host-side snapshot, no sync."""
    stats = torch.cuda.memory.memory_stats_as_nested_dict(device)
    allocated = stats.get('allocated_bytes', {}).get('all', {})
    reserved = stats.get('reserved_bytes', {}).get('all', {})
    return dict(allocated=allocated.get('current', 0),
                reserved=reserved.get('current', 0),
                peakAllocated=allocated.get('peak', 0),
                peakReserved=reserved.get('peak', 0))
