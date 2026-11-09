"""Particle density estimation and its spatial gradient.

Plain SPH kernel-summation density (`density`) and density gradient
(`gradRho`), plus a gradient-renormalization-corrected density gradient
(`gradRhoL`) used by delta-SPH's density diffusion term.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .density import computeDensities
    from .gradRho import computeGradRho
    from .gradRhoL import computeGradRhoL

    __all__ = ['computeDensities', 'computeGradRho', 'computeGradRhoL']