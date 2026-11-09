"""Shared projection lifecycle and ACSPH wall primitives; native solvers live in iisph/dfsph."""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    __all__ = []
