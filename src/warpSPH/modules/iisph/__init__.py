"""Stateless native IISPH pressure projection with sampled walls."""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .solver import IISPHResult, computeIISPHCoefficients, computeIISPHProjectionGeometry, solveIISPH
    from .initialization import initializeIISPHBoundaries
    from .wp_wallGradient import computeIISPHWallGradient
    from .wp_gradientSum import computeIISPHGradientSum
    from .wp_pressureDiagonal import computeIISPHPressureDiagonal
    from .boundaryPressureAcceleration import computeIISPHBoundaryPressureAcceleration
    from .wp_contactPressureDiagonal import computeIISPHContactPressureDiagonal
    from .wp_densityRate import computeIISPHDensityRate
    from .wp_pressureAcceleration import computeIISPHPressureAcceleration, computeIISPHPressureOperator
    from .updates import assembleIISPHUpdate, maskIISPHUpdate

    __all__ = ['IISPHResult', 'initializeIISPHBoundaries',
               'computeIISPHCoefficients',
               'computeIISPHProjectionGeometry',
               'solveIISPH',
               'computeIISPHWallGradient', 'computeIISPHGradientSum',
               'computeIISPHPressureDiagonal', 'computeIISPHContactPressureDiagonal',
               'computeIISPHBoundaryPressureAcceleration',
               'computeIISPHDensityRate', 'computeIISPHPressureAcceleration',
               'computeIISPHPressureOperator',
               'assembleIISPHUpdate', 'maskIISPHUpdate']
