"""Borrow the established fixed compact grid without allocating a particle CSR."""
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution


def borrow_grid(adjacency):
    if not isinstance(adjacency, CompactHashMap):
        return [], 0., 0
    fields = [adjacency.sortIndex, adjacency.hashTable, adjacency.sortedCellTable,
              adjacency.qMin, adjacency.numCells, adjacency.cellOffsets]
    check_execution(*fields)
    return fields, float(adjacency.hCell), int(adjacency.searchRadius)
