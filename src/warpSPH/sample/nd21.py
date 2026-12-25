"""The unmodified NDSPMHD v2.1 mshk1 Brio–Wu initial conditions."""

import torch
from warpSPHCore import get_torch_precision

from ..modules.spmhd.nd21_density import nd21Density
from ..systems.nd21 import ALPHA_MIN, BACKGROUND_BX, ND21Config, ND21State


def brioWuND21(config=None, *, device='cpu'):
    """Initialize the 1.5D example from its released parameters."""
    if get_torch_precision() != torch.float64:
        raise ValueError('The NDSPMHD v2.1 reference requires warpSPHCore_PRECISION=float64')
    if torch.device(device).type != 'cpu':
        raise ValueError('The NDSPMHD v2.1 reference sampler requires CPU')
    config = ND21Config() if config is None else config
    # setup_shockND and set_uniform_cartesian(fill=.true.): choose counts
    # from nominal spacings, then fill each half, including the extended ends.
    widthLeft, widthRight = -config.xmin, config.xmax
    nLeft = int(widthLeft / config.psep)
    nRight = int(widthRight / (8 * config.psep))
    if min(nLeft, nRight) < 4:
        raise ValueError('Need at least four physical particles on each side')
    dxLeft, dxRight = widthLeft / nLeft, widthRight / nRight
    indicesLeft = torch.arange(nLeft, dtype=torch.float64)
    indicesRight = torch.arange(nRight, dtype=torch.float64)
    x = torch.cat((config.xmin + indicesLeft * dxLeft + 0.5 * dxLeft,
                   indicesRight * dxRight + 0.5 * dxRight))
    left = x < 0.
    rho = torch.where(left, torch.ones_like(x), torch.full_like(x, 0.125))
    m = torch.full_like(x, dxLeft)
    h = config.hfact * (m / rho)
    zero = torch.zeros_like(x)
    # iener=2 and imhd=11 evolve u and B directly. The density sum changes
    # the pressure at the discontinuity while leaving the assigned u intact.
    state = ND21State(x=x, m=m, rho=rho, h=h, vx=zero.clone(), vy=zero.clone(),
                      bx=torch.full_like(x, BACKGROUND_BX), by=torch.where(left, 1., -1.).to(x.dtype),
                      en=torch.where(left, torch.ones_like(x), torch.full_like(x, 0.8)),
                      alpha=torch.full_like(x, ALPHA_MIN), omega=torch.ones_like(x))
    return nd21Density(state, config).state, config
