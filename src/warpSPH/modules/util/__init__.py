"""Generic per-particle neighbor reductions shared across schemes: neighbor
counting and a generic (unweighted) neighbor-value sum.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .wp_numNeighbors import countNeighborsWarp, countNeighbors
    from .wp_sum import warpSum, sumOverNeighbors

    __all__ = ['countNeighborsWarp', 'warpSum', 'sumOverNeighbors', 'countNeighbors']