"""Borrow existing physical rows for interpolation at their ghost positions."""
from dataclasses import replace
from warpSPHCore import AdjacencyList, CompactHashMap


def ghostAdjacency(adjacency, rows):
    if isinstance(adjacency, CompactHashMap):
        return adjacency
    if not isinstance(adjacency, AdjacencyList):
        return None
    if isinstance(adjacency.hashMap, CompactHashMap):
        return adjacency.hashMap
    # The physical SuperSymmetric list includes every scatter-support neighbor
    # at these exact physical query positions. Gather only row metadata; keep
    # reference IDs global and borrow J without copying or reconstructing COO.
    # Selected offsets need not be contiguous or start at zero.
    return replace(adjacency, paddedI=None, numNeighbors=adjacency.numNeighbors.index_select(0, rows),
        edgeOffsets=adjacency.edgeOffsets.index_select(0, rows), numRows=rows.numel(),
        numEdges=None, queryPositions=None, querySupports=None, searchContext=None)
