"""Pressure-gradient / pressure-force terms: the symmetric SPH pressure
force, a surface-aware variant supporting several pressure-symmetrization
formulations, and the IISPH pressure acceleration used by the incompressible
solvers.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .symmetricForce import pressureForce_warp as computePressureForceSymmetric
    # from .wp_surfaceAware import computePressureSurfaceAwareWarp as computePressureForceSurfaceAware
    from .surfaceAware import computePressureForceSurfaceAware, antuonoSwitch
    from .wp_perSidePressure import computePerSidePressureWarp

    __all__ = ['computePressureForceSymmetric', 'computePressureForceSurfaceAware', 'antuonoSwitch', 'computePerSidePressureWarp']