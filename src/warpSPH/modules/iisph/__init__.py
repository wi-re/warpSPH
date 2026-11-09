"""Stateless native IISPH pressure projection and static-wall coupling."""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .solver import IISPHResult, computeIISPHCoefficients, computeIISPHProjectionGeometry, solveIISPH
    from .initialization import initializeIISPHBoundaries
    from .boundaryIntegrals import computeIISPHBoundaryIntegrals
    from .contactPoints import computeIISPHContactPoints
    from .boundaryPressureAcceleration import computeIISPHBoundaryPressureAcceleration
    from .wp_wallGradient import computeIISPHWallGradient
    from .wp_gradientSum import computeIISPHGradientSum
    from .wp_pressureDiagonal import computeIISPHPressureDiagonal
    from .wp_contactPressureDiagonal import computeIISPHContactPressureDiagonal
    from .wp_densityRate import computeIISPHDensityRate
    from .wp_pressureAcceleration import computeIISPHPressureAcceleration, computeIISPHPressureOperator
    from .updates import assembleIISPHUpdate, maskIISPHUpdate

    __all__ = ['IISPHResult', 'initializeIISPHBoundaries',
               'computeIISPHCoefficients', 'computeIISPHBoundaryIntegrals',
               'computeIISPHProjectionGeometry',
               'computeIISPHContactPoints', 'computeIISPHBoundaryPressureAcceleration', 'solveIISPH',
               'computeIISPHWallGradient', 'computeIISPHGradientSum',
               'computeIISPHPressureDiagonal', 'computeIISPHContactPressureDiagonal',
               'computeIISPHDensityRate', 'computeIISPHPressureAcceleration',
               'computeIISPHPressureOperator',
               'assembleIISPHUpdate', 'maskIISPHUpdate']
