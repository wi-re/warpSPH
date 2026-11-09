"""delta-SPH diffusive stabilization terms: density diffusion (the eponymous
delta term, plus related non-renormalized/density-only variants) and an
artificial-viscosity-style velocity (momentum) dissipation term.
"""

from warpSPH._lazy_namespace import install as _install_native_namespace

if not _install_native_namespace(globals(), __name__):

    from .wp_densityDelta import computeDensityDiffusionDeltaSPH
    from .wp_viscosityDelta import computeVelocityDiffusionDeltaSPH, nuToAlpha, alphaToNu
    from .velocityDissipation import computeVelocityDiffusion
    from .densityDiffusion import computeDensityDiffusion, computeScalarFieldDiffusion


    __all__ = ['computeDensityDiffusionDeltaSPH', 'computeVelocityDiffusionDeltaSPH', 'nuToAlpha', 'alphaToNu', 'computeVelocityDiffusion', 'computeDensityDiffusion', 'computeScalarFieldDiffusion']