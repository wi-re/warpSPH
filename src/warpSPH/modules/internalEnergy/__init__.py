"""Internal-energy time derivative for the Monaghan-style compressible
scheme (pressure-velocity-divergence work term).
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .dudt import compute_dudt_warp as computeDudtMonaghan

    __all__ = ['computeDudtMonaghan']