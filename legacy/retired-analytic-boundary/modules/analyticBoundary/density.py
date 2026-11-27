"""Physical wall contribution to a particle summation density."""

import torch
from ...boundary.provider import bindBodies


def computeWallDensity(state, config, schemeConfig, *, representation='auto', massDensity=1.0, support=None):
    """Integrate solid mass density against W; sampled solids are in the particle sum.

    This evaluation needs geometry only, without contact-pressure reconstruction,
    gravity, or pressure-solver coefficients. Solid packing is calibrated during
    initialization; this function uses the ordinary kernel integral.
    """
    if hasattr(schemeConfig, 'fluxbridgeDomain'):
        if representation == 'particles':
            raise ValueError('FluxBridge geometry cannot be replaced by absent wall particles')
        from .fluxbridgeDevice import resolveFluxBridgeWall
        return resolveFluxBridgeWall(state, config, schemeConfig).density(massDensity)
    provider = getattr(schemeConfig, 'boundaryProvider', None)
    if representation == 'particles' or (representation == 'auto' and provider is None):
        return torch.zeros_like(state.masses)
    if provider is None:
        raise ValueError('Analytic wall density requires a boundaryProvider')
    bindBodies(provider, getattr(provider, 'rigidBodies', schemeConfig.rigidBodies))
    from .fluxbridgeDensity import densityIntegral
    integral = densityIntegral(provider, state, config.kernel, support)
    if support is None:
        support = float(state.supports[0])
    if integral is None:
        aggregate = provider.aggregate(state, support, config.kernel, lean=True)
        integral = aggregate.out['lam'].sum(0)
    packing = float(getattr(schemeConfig, 'analyticWallMass', 1.0))
    return massDensity * (packing * integral.to(state.masses))
