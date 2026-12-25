"""Initial conditions for the released NDSPMHD v2.1 1D shock tubes."""

from dataclasses import replace

import torch
from warpSPHCore import get_torch_precision

from ..modules.spmhd.nd21_density import nd21Density
from ..systems.nd21 import ALPHA_MIN, ND21State, nd21Config


_CASES = {
    # Left/right (rho, P, vy, vz, By, Bz) from the corresponding .shk file.
    'mshk1': ((1., 1., 0., 0., 1., 0.), (0.125, 0.1, 0., 0., -1., 0.)),
    'mshk3': ((1.08, 0.95, 0.01, 0.5, 1.015541, 0.5641896),
              (1., 1., 0., 0., 1.128379, 0.5641896)),
    'mshk7': ((1., 20., 0., 0., 1.410474, 0.), (1., 1., 0., 0., 1.410474, 0.)),
}


def _coordinates(config, rhoLeft, rhoRight):
    dxLeft = config.psep
    dxRight = dxLeft * (rhoLeft / rhoRight)

    def fill(start, dx, count):
        return start + torch.arange(count, dtype=torch.float64) * dx + 0.5 * dx

    if abs(rhoLeft - rhoRight) > 1e-6:
        # setup_shockND sets fill=.true. for each half separately.
        widthLeft, widthRight = -config.xmin, config.xmax
        nLeft, nRight = int(widthLeft / dxLeft), int(widthRight / dxRight)
        if min(nLeft, nRight) < 4:
            raise ValueError('Need at least four physical particles on each side')
        x = torch.cat((fill(config.xmin, widthLeft / nLeft, nLeft),
                       fill(0., widthRight / nRight, nRight)))
        mass = widthLeft * rhoLeft / nLeft
    else:
        # adjustbound=.true. is unused by the 1D Cartesian branch.
        width = config.xmax - config.xmin
        count = int(width / dxLeft)
        if count < 8:
            raise ValueError('Need at least eight physical particles')
        x = fill(config.xmin, dxLeft, count)
        mass = rhoLeft * width / count
    return x, mass, dxRight


def _fixedParents(x, config, dxRight):
    if config.reflecting:
        fixed = torch.zeros_like(x, dtype=torch.bool)
        return fixed, torch.full_like(x, -1, dtype=torch.long)
    # setup_shockND marks the buffer using nominal, not filled, spacings.
    strip = 1.1 * 2. * config.hfact
    left = x < config.xmin + strip * config.psep
    right = x > config.xmax - strip * dxRight
    fixed = left | right
    interior = torch.where(~fixed)[0]
    if interior.numel() < 2:
        raise ValueError('Need two mobile particles between the fixed strips')
    parents = torch.full_like(x, -1, dtype=torch.long)
    parents[left] = interior[0]
    parents[right] = interior[-1]
    return fixed, parents


def shockND21(case, config=None, *, device='cpu'):
    """Initialize mshk1, mshk3 or the cubic mshk7 from the released inputs."""
    if case not in _CASES:
        raise ValueError(f'Unknown NDSPMHD v2.1 1D shock {case!r}')
    if torch.device(device).type != 'cpu':
        raise ValueError('The NDSPMHD v2.1 reference sampler requires CPU')
    if get_torch_precision() != torch.float64:
        raise ValueError('NDSPMHD v2.1 requires warpSPHCore_PRECISION=float64')
    config = nd21Config(case) if config is None else config
    (rhoL, pL, vyL, vzL, byL, bzL), (rhoR, pR, vyR, vzR, byR, bzR) = _CASES[case]
    x, mass, dxRight = _coordinates(config, rhoL, rhoR)

    def jump(left, right, middle=None):
        middle = 0.5 * (left + right) if middle is None else middle
        return torch.where(x < 0., torch.full_like(x, left),
                           torch.where(x > 0., torch.full_like(x, right), torch.full_like(x, middle)))

    rho = jump(rhoL, rhoR)
    m = torch.full_like(x, mass)
    gam1 = config.gamma - 1.
    u = jump(pL / (gam1 * rhoL), pR / (gam1 * rhoR), (pL + pR) / (gam1 * (rhoL + rhoR)))
    fixed, parents = _fixedParents(x, config, dxRight)
    state = ND21State(x=x, m=m, rho=rho, h=config.hfact * (m / rho),
                      vx=jump(config.vxLeft, config.vxRight, config.vxLeft),
                      vy=jump(vyL, vyR, vyL), vz=jump(vzL, vzR, vzL),
                      bx=torch.full_like(x, config.backgroundBx), by=jump(byL, byR), bz=jump(bzL, bzR),
                      en=u, alpha=torch.full_like(x, ALPHA_MIN), omega=torch.ones_like(x),
                      alphaB=torch.full_like(x, config.alphaBMin), fixed=fixed, fixedParent=parents)
    state = nd21Density(state, config).state
    if config.imhd == 1:
        # primitive2conservative divides by the already summed mass density.
        state = replace(state, bx=state.bx / state.rho, by=state.by / state.rho, bz=state.bz / state.rho)
    return state, config


def brioWuND21(config=None, *, device='cpu'):
    """Initialize the v2.1 mshk1 Brio–Wu example."""
    return shockND21('mshk1', config, device=device)
