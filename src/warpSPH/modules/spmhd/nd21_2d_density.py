"""Periodic support and mass-density summation from NDSPMHD v2.1 in 2D."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import torch
import warp as wp
from warpSPHCore import DomainDescription, PointCloud, SupportScheme, buildVerletList
from warpSPHCore.math.periodic import minimum_image_displacement

from .nd21_density import ND21Pairs

if TYPE_CHECKING:
    from ...systems.nd21_2d import ND21State2D


class ND21DensityResult2D(NamedTuple):
    state: ND21State2D
    pairs: ND21Pairs
    drho: torch.Tensor
    dh: torch.Tensor
    iterations: int


_TABLE_INTERVALS = 4000
_KERNEL_PI = 3.141592653589
_RADII = {0: 2., 3: 3.}


@lru_cache(maxsize=len(_RADII))
def _table(ikernel):
    """Reproduce the two independently interpolated tables in kernelND.f90."""
    radius = _RADII[ikernel]
    step = radius**2 / _TABLE_INTERVALS
    q2 = torch.arange(_TABLE_INTERVALS + 1, dtype=torch.float64) * step
    q = q2.sqrt()
    if ikernel == 0:
        norm = 10. / (7. * _KERNEL_PI)
        w = torch.where(q < 1., 1. - 1.5 * q2 + 0.75 * q * q2, 0.25 * (2. - q).pow(3))
        grad = torch.where(q < 1., -3. * q + 2.25 * q2, -0.75 * (2. - q).square())
    else:
        norm = 7. / (478. * _KERNEL_PI)
        q4 = q2.square()
        outer = 3. - q
        inner = 2. - q
        outerGrad = -5. * outer.pow(4)
        middleGrad = outerGrad + 30. * inner.pow(4)
        w = torch.where(q < 1., 66. - 60. * q2 + 30. * q4 - 10. * q4 * q,
                        torch.where(q < 2., outer.pow(5) - 6. * inner.pow(5), outer.pow(5)))
        grad = torch.where(q < 1., middleGrad - 75. * (1. - q).pow(4),
                           torch.where(q < 2., middleGrad, outerGrad))
    return w * norm, grad * norm, step


def nd21Kernel2D(q2, ikernel):
    """Dimensionless W and radial derivative from the release's FP64 q² table."""
    w, dw, step = _table(ikernel)
    inverseStep = 1. / step
    low = (q2 * inverseStep).long().clamp(0, _TABLE_INTERVALS)
    high = (low + 1).clamp_max(_TABLE_INTERVALS)
    delta = q2 - low.to(q2.dtype) * step
    return (w[low] + (w[high] - w[low]) * inverseStep * delta,
            dw[low] + (dw[high] - dw[low]) * inverseStep * delta)


def _periodicDomain(x, config):
    return DomainDescription(x.new_tensor(config.xmin), x.new_tensor(config.xmax),
                             torch.ones(2, dtype=torch.bool, device=x.device), 2)


def nd21Pairs2D(x, h, config):
    """Directed periodic union supports with signed displacement x_i-x_j.

    The release forms periodic ghost images. With a support radius below
    half the shortest period there is at most one image per directed pair.
    """
    if x.device.type != 'cpu' or x.dtype != torch.float64 or h.dtype != x.dtype:
        raise ValueError('NDSPMHD v2.1 2D periodic pairs require CPU FP64')
    wp.init()
    return _pairs(x, h, config.ikernel, _periodicDomain(x, config))


def _pairs(x, h, ikernel, domain):
    radius = _RADII[ikernel]
    lengths = domain.max - domain.min
    supports = radius * h
    if float(supports.max()) >= 0.5 * float(lengths.min()):
        raise ValueError('NDSPMHD minimum-image support must fit within half the shortest period')
    graph = buildVerletList(PointCloud(x, supports), domain, 1., SupportScheme.SuperSymmetric)
    i, j = graph.livePairs()
    keep = i != j
    i, j = i[keep].long(), j[keep].long()
    dx = minimum_image_displacement(x[i] - x[j], domain.periodic, lengths)
    r2 = dx[:, 0].square() + dx[:, 1].square()
    invHi, invHj = h[i].reciprocal(), h[j].reciprocal()
    invHi2, invHj2 = invHi.square(), invHj.square()
    q2i, q2j = r2 * invHi2, r2 * invHj2
    wi, gi = nd21Kernel2D(q2i, ikernel)
    wj, gj = nd21Kernel2D(q2j, ikernel)
    return ND21Pairs(i, j, r2.sqrt(), dx, wi * invHi2, wj * invHj2, gi * invHi2 * invHi, gj * invHj2 * invHj,
                     q2i < radius**2, q2j < radius**2)


def _densitySums(state, pairs, selfWeight, fullSweep):
    i, j = pairs.i, pairs.j
    invH = state.h.reciprocal()
    invHi = invH[i]
    selfDensity = state.m * (selfWeight * invH.square())
    mass = state.m[j]
    rho = selfDensity.index_add(0, i, mass * pairs.wi)
    dwdh = -pairs.distance * pairs.gradWi * invHi - 2. * pairs.wi * invHi
    dwdhSum = (-2. * selfDensity * invH).index_add(0, i, mass * dwdh)
    direction = pairs.dx / (pairs.distance[:, None] + torch.finfo(state.h.dtype).eps)
    dv = state.v[i, :2] - state.v[j, :2]
    normalJump = (dv * direction).sum(dim=1)
    continuity = torch.zeros_like(invH).index_add(0, i, mass * normalJump * pairs.gradWi)
    rows = i if fullSweep else i[pairs.activeI]
    neighbourCount = torch.bincount(rows, minlength=state.x.shape[0]) + 1
    return rho, dwdhSum, continuity, neighbourCount


def nd21Density2D(state, config):
    """Iterate the release's rho/h constraint and return true Omega and rates.

    An accepted row keeps the h used for its density sum. The 2D relation
    is h=hfact sqrt(m/rho) and dh/drho=-h/(2 rho).
    """
    hEntry = state.h
    if state.x.device.type != 'cpu' or state.x.dtype != torch.float64 or hEntry.dtype != state.x.dtype:
        raise ValueError('NDSPMHD v2.1 2D density requires CPU FP64')
    if not bool((hEntry > torch.finfo(hEntry.dtype).tiny).all()):
        raise ValueError('NDSPMHD density requires positive h')
    wp.init()
    domain = _periodicDomain(state.x, config)
    selfWeight = _table(config.ikernel)[0][0]
    active = torch.ones_like(hEntry, dtype=torch.bool)
    drho = torch.zeros_like(hEntry)
    dh = torch.zeros_like(hEntry)
    for iteration in range(1, config.maxdensits + 2):
        pairs = _pairs(state.x, state.h, config.ikernel, domain)
        fullSweep = iteration == 1 or bool(active.all())
        rho, dwdh, rate, count = _densitySums(state, pairs, selfWeight, fullSweep)
        if config.idivbzero == 2 and not fullSweep:
            # density_partial resets native psi on every visited MHD row.
            # conservative2primitive subsequently copies it to periodic images.
            state = replace(state, psi=state.psi.masked_fill(active, 0.))
        dhdrho = -state.h / (2 * rho)
        omega = 1. - dhdrho * dwdh
        omega = torch.where(omega == 0., 1., omega)
        constraint = state.m / (state.h / config.hfact).square() - rho
        proposed = state.h - constraint / (omega / dhdrho)
        proposed = torch.maximum(0.8 * state.h, torch.minimum(1.2 * state.h, proposed))
        fallback = (proposed <= 0.) | (omega <= 0.) | (iteration > 100)
        proposed = torch.where(fallback, config.hfact * (state.m / rho).sqrt(), proposed)
        proposed = torch.where(count <= 1, state.h + config.psep, proposed)
        unfinished = active & (((proposed - state.h).abs() / hEntry >= config.tolh) | (omega <= 0.))

        drho = torch.where(active, rate * omega.reciprocal(), drho)
        dh = torch.where(active, dhdrho * drho, dh)
        state = replace(state, rho=torch.where(active, rho, state.rho), omega=torch.where(active, omega, state.omega))
        if not bool(unfinished.any()):
            return ND21DensityResult2D(state, pairs, drho, dh, iteration)
        state = replace(state, h=torch.where(unfinished, proposed, state.h))
        active = unfinished
    raise RuntimeError('NDSPMHD 2D density iteration did not converge')
