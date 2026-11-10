"""Geometry-based pressure observations on saved 2-D particle states.

These are diagnostics, not boundary conditions or solver error estimators.
The upper-envelope sample sees the exposed upper surface, not enclosed cavities.
A bottom second difference removes a locally linear hydrostatic profile, but
physical pressure curvature during an impact can also contribute. Report its
history and spatial distribution alongside the video rather than a pass limit.
"""
from __future__ import annotations

import numpy as np


def _summary(values):
    values = np.asarray(values)
    if not len(values):
        return dict(count=0, mean=None, rms=None, p01=None, p99=None)
    return dict(count=len(values), mean=float(values.mean()),
                rms=float(np.sqrt(np.mean(values**2))),
                p01=float(np.quantile(values, .01)),
                p99=float(np.quantile(values, .99)))


def pressure_bands(positions, pressures, fluid, dx, *, floor=None,
                   atmospheric_pressure=0., surface=True):
    """Observe fluid pressure in physical coordinates, independently of flags.

    Use cells 2dx wide. The upper sample lies within 0.75dx of the highest
    fluid in that cell or its two adjacent cells, and at least 1.5dx from any
    nonfluid particle. Bottom rows are successive dx strips above ``floor``;
    each cell contributes a median per row to avoid weighting dense patches.
    Second differences require at least two fluid particles in all three rows.
    Returned bottom cell coordinates/contrasts support inspection of hot spots.
    Call with high+low coordinates when compensated positions are available.
    """
    x = np.asarray(positions, dtype=np.float64)
    p = np.asarray(pressures, dtype=np.float64)
    f = np.asarray(fluid, dtype=bool)
    if (x.ndim != 2 or x.shape[1] != 2 or p.shape != (len(x),)
            or f.shape != p.shape or not np.isfinite(dx) or dx <= 0
            or not np.isfinite(x).all() or not np.isfinite(p).all()):
        raise ValueError('Finite 2-D positions, scalar pressures and positive dx required')
    if not f.any():
        raise ValueError('At least one fluid particle required')
    xf, pf = x[f], p[f]
    origin = float(xf[:, 0].min())
    columns = np.floor((xf[:, 0] - origin) / (2 * dx)).astype(int)
    result = dict(dx=float(dx), columnWidth=2*float(dx))
    if surface:
        top = np.full(int(columns.max())+1, -np.inf)
        np.maximum.at(top, columns, xf[:, 1])
        padded = np.pad(top, (1, 1), constant_values=-np.inf)
        envelope = np.maximum.reduce([padded[:-2], padded[1:-1], padded[2:]])
        exposed = xf[:, 1] >= envelope[columns] - .75*dx
        if (~f).any():
            from scipy.spatial import cKDTree
            clearance = cKDTree(x[~f]).query(xf, k=1)[0]
            exposed &= clearance > 1.5*dx
        result['upperSurface'] = _summary(pf[exposed] - atmospheric_pressure)
        result['upperSurface']['definition'] = 'Pressure relative to atmosphere on geometric upper envelope; finite-depth particle centers, no cavity claim'
    if floor is not None:
        if not np.isfinite(floor):
            raise ValueError('Finite floor required')
        row = np.floor((xf[:, 1] - floor) / dx).astype(int)
        samples = []
        for col in np.unique(columns):
            bands = [pf[(columns == col) & (row == k)] for k in range(3)]
            if min(map(len, bands)) < 2:
                continue
            medians = [float(np.median(a)) for a in bands]
            samples.append(dict(x=origin+(col+.5)*2*dx, rows=medians,
                                secondDifference=medians[0]-2*medians[1]+medians[2]))
        contrast = np.array([a['secondDifference'] for a in samples])
        bottom = pf[(xf[:, 1] > floor) & (xf[:, 1] < floor+3*dx)]
        result['bottom'] = dict(floor=float(floor), pressure=_summary(bottom),
            rowSecondDifference=_summary(contrast), cells=samples,
            definition='p(row0)-2p(row1)+p(row2), using cell medians; linear pressure profiles cancel, physical curvature may remain')
    return result
