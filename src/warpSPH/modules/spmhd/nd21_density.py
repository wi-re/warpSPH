"""Neighbour geometry and density iteration for the NDSPMHD 2.1 1D shock."""

from __future__ import annotations

from dataclasses import fields, replace
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import torch
import warp as wp
from warpSPHCore import DomainDescription, PointCloud, SupportScheme, buildVerletList

if TYPE_CHECKING:
    from ...systems.nd21 import ND21State


class ND21Pairs(NamedTuple):
    i: torch.Tensor
    j: torch.Tensor
    distance: torch.Tensor
    dx: torch.Tensor
    wi: torch.Tensor
    wj: torch.Tensor
    gradWi: torch.Tensor
    gradWj: torch.Tensor
    activeI: torch.Tensor
    activeJ: torch.Tensor


class ND21DensityResult(NamedTuple):
    state: ND21State
    withGhosts: ND21State
    pairs: ND21Pairs
    drho: torch.Tensor
    dh: torch.Tensor
    iterations: int
    ghostParent: torch.Tensor


_TABLE_INTERVALS = 4000
_TABLE_STEP = 4. / _TABLE_INTERVALS
_CUBIC_NORMALIZATION = 0.66666666666


@lru_cache(maxsize=1)
def _cubicTable():
    q2 = torch.arange(_TABLE_INTERVALS + 1, dtype=torch.float64) * _TABLE_STEP
    q = q2.sqrt()
    delta = 2. - q
    w = torch.where(q < 1., 1. - 1.5 * q2 + 0.75 * q * q2, 0.25 * delta.pow(3))
    dw = torch.where(q < 1., -3. * q + 2.25 * q2, -0.75 * delta.square())
    return w * _CUBIC_NORMALIZATION, dw * _CUBIC_NORMALIZATION


def nd21Kernel(q2):
    """Dimensionless cubic W and radial derivative, linearly tabulated in q².

    NDSPMHD kernelND.f90 tabulates the derivative independently from W.
    It also specifies the truncated decimal 1D normalization above.
    """
    w, dw = _cubicTable()
    inverseStep = 1. / _TABLE_STEP
    low = torch.clamp((q2 * inverseStep).long(), 0, _TABLE_INTERVALS)
    high = torch.clamp_max(low + 1, _TABLE_INTERVALS)
    fraction = (q2 - low.to(q2.dtype) * _TABLE_STEP) * inverseStep
    return (w[low] + (w[high] - w[low]) * fraction,
            dw[low] + (dw[high] - dw[low]) * fraction)


def nd21Pairs(x, h, *, numReal=None):
    """Return both directions of each pair inside either particle's support.

    The release uses independent side evaluations. gradWi and gradWj are
    radial derivatives and must be multiplied by the signed pair direction.
    Self density is added separately, and two ghost rows never interact.
    """
    wp.init()
    pad = 2 * h.max()
    domain = DomainDescription((x.min() - pad).reshape(1), (x.max() + pad).reshape(1),
                               torch.tensor([False]), 1)
    points = PointCloud(x[:, None], 2 * h)
    adjacency = buildVerletList(points, domain, 1., SupportScheme.SuperSymmetric)
    i, j = (indices.long() for indices in adjacency.livePairs())
    keep = i != j
    if numReal is not None:
        keep &= (i < numReal) | (j < numReal)
    order = torch.argsort(i[keep] * x.numel() + j[keep])
    i, j = i[keep][order], j[keep][order]
    dx = x[i] - x[j]
    r2 = dx.square()
    hi, hj = 1. / h[i], 1. / h[j]
    qi2, qj2 = r2 * hi.square(), r2 * hj.square()
    wi, gi = nd21Kernel(qi2)
    wj, gj = nd21Kernel(qj2)
    return ND21Pairs(i, j, r2.sqrt(), dx, wi * hi, wj * hj, gi * hi.square(), gj * hj.square(),
                     qi2 < 4., qj2 < 4.)


def _ghostGeometry(state, config):
    if not config.reflecting:
        return torch.empty(0, dtype=torch.long), state.x[:0]
    distance = torch.stack((config.xmax - state.x, state.x - config.xmin), dim=1)
    parent, side = torch.where((distance > 0.) & (distance < 2 * state.h[:, None]))
    walls = state.x.new_tensor((config.xmax, config.xmin))
    wall = walls[side]
    reflected = wall - (state.x[parent] - wall)
    return parent, reflected


def _copyGhosts(state, parents, reflected):
    if parents.numel() == 0:
        return state
    values = {entry.name: getattr(state, entry.name) for entry in fields(state)}
    values = {name: torch.cat((value, value[parents])) for name, value in values.items()}
    values['x'] = torch.cat((state.x, reflected))
    values['vx'] = torch.cat((state.vx, -state.vx[parents]))
    return replace(state, **values)


def nd21Ghosts(state, config):
    """Append the reflecting-wall images in source parent order."""
    parents, positions = _ghostGeometry(state, config)
    return _copyGhosts(state, parents, positions), parents


def _densitySums(state, extended, pairs, firstPass):
    """Self term, mass sum, h derivative, and uncorrected continuity sum."""
    n = state.x.numel()
    keep = (pairs.i < n) & pairs.activeI
    i, j = pairs.i[keep], pairs.j[keep]
    r, dx, wi, grad = (value[keep] for value in (pairs.distance, pairs.dx, pairs.wi, pairs.gradWi))
    invH = 1. / state.h
    selfDensity = state.m * _CUBIC_NORMALIZATION * invH
    mass = extended.m[j]
    dwdh = -r * grad * invH[i] - wi * invH[i]
    signed = dx / (r + torch.finfo(r.dtype).eps)
    density = selfDensity.index_add(0, i, mass * wi)
    dwdhSum = (-selfDensity * invH).index_add(0, i, mass * dwdh)
    rate = torch.zeros_like(invH).index_add(0, i, mass * (state.vx[i] - extended.vx[j]) * signed * grad)
    # Full summation counts the union; subsequent partial sweeps use h_i.
    rows = pairs.i[pairs.i < n] if firstPass else i
    neighbourCount = torch.bincount(rows, minlength=n) + 1
    return density, dwdhSum, rate, neighbourCount


def nd21Density(state, config):
    """Solve the v2.1 mass-density and h relation, retaining accepted iterates.

    The Newton convergence test is relative to each entry h. When the
    correction is small enough, the release keeps the h used to evaluate rho
    and Omega, rather than taking the final Newton update.
    """
    nReal = state.x.numel()
    hEntry = state.h
    if bool((hEntry <= torch.finfo(hEntry.dtype).tiny).any()):
        raise ValueError('NDSPMHD density requires positive h')
    fixedRows = torch.where(state.fixed)[0]
    fixedParents = state.fixedParent[fixedRows]
    active = ~state.fixed
    drho = torch.zeros_like(hEntry)
    dh = torch.zeros_like(hEntry)
    parent, reflected = _ghostGeometry(state, config)
    linkedHMax = state.h.max()
    for iteration in range(1, config.maxdensits + 2):
        extended = _copyGhosts(state, parent, reflected)
        pairs = nd21Pairs(extended.x, extended.h, numReal=nReal)
        rho, dwdh, rate, neighbourCount = _densitySums(state, extended, pairs, iteration == 1)
        dhdrho = -state.h / rho
        omega = 1. - dhdrho * dwdh
        omega = torch.where(omega == 0., 1., omega)
        proposed = state.h - (state.m / (state.h / config.hfact) - rho) / (omega / dhdrho)
        proposed = torch.maximum(0.8 * state.h, torch.minimum(1.2 * state.h, proposed))
        fallback = (proposed <= 0.) | (omega <= 0.) | (iteration > 100)
        proposed = torch.where(fallback, config.hfact * (state.m / rho), proposed)
        isolated = neighbourCount <= 1
        proposed = torch.where(isolated, state.h + config.psep, proposed)
        unfinished = active & (((proposed - state.h).abs() / hEntry >= config.tolh) | (omega <= 0.))

        drho = torch.where(active, rate * (1. / omega), drho)
        dh = torch.where(active, dhdrho * drho, dh)
        state = replace(state, rho=torch.where(active, rho, state.rho),
                        omega=torch.where(active, omega, state.omega))
        state = replace(state, h=torch.where(unfinished, proposed, state.h))
        if fixedRows.numel():
            # iterate_density mirrors the closest real row after every sweep.
            state = replace(state, rho=state.rho.index_copy(0, fixedRows, state.rho[fixedParents]),
                            h=state.h.index_copy(0, fixedRows, state.h[fixedParents]),
                            omega=state.omega.index_copy(0, fixedRows, state.omega[fixedParents]))
            drho = drho.index_copy(0, fixedRows, drho[fixedParents])
            dh = dh.index_copy(0, fixedRows, dh[fixedParents])
        if not bool(unfinished.any()):
            extended = _copyGhosts(state, parent, reflected)
            if fixedRows.numel():
                pairs = nd21Pairs(extended.x, extended.h, numReal=nReal)
            return ND21DensityResult(state, extended, pairs, drho, dh, iteration, parent)
        if bool((unfinished & ((proposed > linkedHMax) | isolated)).any()):
            parent, reflected = _ghostGeometry(state, config)
            linkedHMax = state.h.max()
        active = unfinished

    raise RuntimeError('NDSPMHD density iteration did not converge')
