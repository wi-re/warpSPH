"""Case-family helpers for `warpSPH.cases`.

Re-exports the compressible-solver IC/BC builders from `compressible/` and the
weakly-compressible domain/obstacle/forcing helpers from `weaklyCompressible.py`,
so `cases/*.py` can import everything it needs from `warpSPH.caseUtils` directly.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .compressible import *
    from .weaklyCompressible import *

    __all__ = []

    __all__.extend(compressible.__all__)
    __all__.extend(weaklyCompressible.__all__)