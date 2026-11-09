"""Equations of state: ideal-gas (compressible) and weakly-compressible
(Tait/Murnaghan-family) pressure closures.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .idealGas import idealGasEOS
    from .weaklyCompressible import weaklyCompressibleEOS
    from .materials import evaluateEOS, refreshEOS, validateMaterialState
    from ...enumTypes import EquationOfState

    __all__ = ['idealGasEOS', 'weaklyCompressibleEOS', 'EquationOfState', 'evaluateEOS', 'refreshEOS', 'validateMaterialState']

    from .conserved import idealGasPrimitives
    __all__ += ['idealGasPrimitives']
