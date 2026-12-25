"""The v2.1 circular Alfvén wave and Orszag–Tang periodic initial conditions."""

from dataclasses import replace
import math

import torch
from warpSPHCore import get_torch_precision

from ..modules.spmhd.nd21_2d_density import nd21Density2D
from ..systems.nd21_2d import ND21State2D, SETUP_PI, WAVE_ANGLE, nd21Config2D


def _alfven(config):
    """setup_alfvenwaveND and the filled 2D close-packed particle order."""
    xmin, ymin = config.xmin
    lx, ly = config.xmax[0] - xmin, config.xmax[1] - ymin
    nx = int(0.999 * lx / config.psep) + 1
    ny = int(0.999 * ly / (0.5 * math.sqrt(3.) * config.psep)) + 1
    ny = 2 * (ny // 2)
    if min(nx, ny) < 2:
        raise ValueError('The Alfvén lattice needs at least two particles on each axis')
    dx, dy = lx / nx, ly / ny
    ix = torch.arange(nx, dtype=torch.float64)
    iy = torch.arange(ny, dtype=torch.float64)
    offset = (0.25 * dx + iy.remainder(2) * (0.5 * dx))[:, None]
    x = xmin + ix[None, :] * dx + offset
    y = ymin + iy[:, None] * dy + dy / 6.
    x = torch.stack((x, y.expand(ny, nx)), dim=2).reshape(-1, 2)

    cosTheta, sinTheta = math.cos(WAVE_ANGLE), math.sin(WAVE_ANGLE)
    phase = 2. * SETUP_PI * (x[:, 0] * cosTheta + x[:, 1] * sinTheta)
    transverse = 0.1 * phase.sin()
    vertical = 0.1 * phase.cos()
    v = torch.stack((-transverse * sinTheta, transverse * cosTheta, vertical), dim=1)
    b = torch.stack((cosTheta - transverse * sinTheta, sinTheta + transverse * cosTheta, vertical), dim=1)
    return x, v, b, 1., 0.1, (ly * lx) / (nx * ny)


def _orszagTang(config):
    """setup_orszagtang2D_mhd: fill a quadrant, then reflect x and y in order."""
    xmin, ymin = config.xmin
    xmax, ymax = config.xmax
    centreX, centreY = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    nx, ny = int((centreX - xmin) / config.psep), int((centreY - ymin) / config.psep)
    if min(nx, ny) < 2:
        raise ValueError('The Orszag–Tang quadrant needs at least two particles on each axis')
    dx, dy = (centreX - xmin) / nx, (centreY - ymin) / ny
    x = xmin + torch.arange(nx, dtype=torch.float64) * dx + 0.5 * dx
    y = ymin + torch.arange(ny, dtype=torch.float64) * dy + 0.5 * dy
    x, y = (a.flatten() for a in torch.meshgrid(x, y, indexing='ij'))
    vx = -(2. * SETUP_PI * (y - ymin)).sin()
    vy = (2. * SETUP_PI * (x - xmin)).sin()
    x, y = torch.cat((x, -x)), y.repeat(2)
    vx, vy = vx.repeat(2), torch.cat((vy, -vy))
    x, y = x.repeat(2), torch.cat((y, -y))
    vx, vy = torch.cat((vx, -vx)), vy.repeat(2)
    v = torch.stack((vx, vy, torch.zeros_like(x)), dim=1)

    bzero = 1. / math.sqrt(4. * SETUP_PI)
    p = 0.5 * bzero**2 * (10. / 3.)
    rho = config.gamma * p
    b = torch.stack((-bzero * (2. * SETUP_PI * (y - ymin)).sin(),
                     bzero * (4. * SETUP_PI * (x - xmin)).sin(), torch.zeros_like(x)), dim=1)
    mass = (rho * ((xmax - xmin) * (ymax - ymin))) / x.numel()
    return torch.stack((x, y), dim=1), v, b, rho, p, mass


def sampleND21(case, config=None, *, device='cpu'):
    """Return the initialized real particles and chosen v2.1 configuration."""
    if torch.device(device).type != 'cpu' or get_torch_precision() != torch.float64:
        raise ValueError('NDSPMHD v2.1 2D sampling requires CPU and warpSPHCore_PRECISION=float64')
    setup = {'mstable': _alfven, 'morstang': _orszagTang}.get(case)
    if setup is None:
        raise ValueError(f'Unknown NDSPMHD v2.1 2D case {case!r}')
    config = nd21Config2D(case) if config is None else config
    x, v, b, rho0, pressure, mass = setup(config)
    rho = x.new_full((len(x),), rho0)
    m = torch.full_like(rho, mass)
    # The release calculates the first mass-density sum before converting B.
    state = ND21State2D(x=x, v=v, b=b, m=m, rho=rho, h=config.hfact * (m / rho).sqrt(),
                        en=torch.full_like(rho, pressure / ((config.gamma - 1.) * rho0)),
                        alpha=torch.full_like(rho, config.alphaMin), omega=torch.ones_like(rho),
                        psi=torch.zeros_like(rho))
    state = nd21Density2D(state, config).state
    if config.imhd == 1:
        state = replace(state, b=state.b / state.rho[:, None])
    return state, config
