"""Native DFSPH projections using IISPH's matched spatial operators."""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .solver import solveDFSPHProjection

    __all__ = ['solveDFSPHProjection']
