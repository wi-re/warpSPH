"""Offline pressure-front measurements for a planar magnetized blast."""

import numpy as np


_DIRECTIONS = ('parallelPlus', 'parallelMinus', 'perpendicularPlus', 'perpendicularMinus')
_STENCIL = 2
_MIN_SAMPLES = 3


def _wedgeLimit(center, bounds, angle, halfAngle):
    """Last radius whose entire angular wedge lies inside the rectangle."""
    wallAngles = np.arange(4)*np.pi/2
    separation = np.abs((wallAngles-angle+np.pi) % (2*np.pi)-np.pi)
    projection = np.maximum(np.cos(np.maximum(separation-halfAngle, 0.)), 0.)
    distances = np.array([bounds[0, 1]-center[0], bounds[1, 1]-center[1],
                          center[0]-bounds[0, 0], center[1]-bounds[1, 0]])
    return float(np.min(distances[projection > 0.]/projection[projection > 0.]))


def _profile(radius, excess, volume, sourceRadius, limit, radialBin):
    count = max(0, int(np.floor((limit-sourceRadius)/radialBin)))
    indices = np.floor((radius-sourceRadius)/radialBin).astype(np.intp)
    use = (indices >= 0) & (indices < count)
    indices, volume = indices[use], volume[use]
    counts = np.bincount(indices, minlength=count)
    weights = np.bincount(indices, weights=volume, minlength=count)
    supported = counts >= _MIN_SAMPLES

    def means(values):
        totals = np.bincount(indices, weights=volume*values[use], minlength=count)
        return np.divide(totals, weights, out=np.full(count, np.nan), where=supported)

    return means(radius), means(excess)


def _front(profile, level, sourceRadius, radialBin, limit):
    radii, excess = profile
    result = dict(status='insufficientCoverage', radius=None, radialBracket=None,
                  radialBin=radialBin, radialLimit=limit, relativePressureRise=level)
    finite = np.isfinite(excess)
    if len(excess) < 2*_STENCIL or finite.sum() < 2*_STENCIL:
        return result
    hot = np.flatnonzero(excess >= level)
    if not hot.size:
        if np.any(np.convolve(finite.astype(int), np.ones(2*_STENCIL, dtype=int), 'valid') == 2*_STENCIL):
            result['status'] = 'belowThreshold'
        return result

    edge = hot[-1]
    if edge >= len(excess)-_STENCIL:
        result['status'] = 'boundaryCensored'
        return result
    if not finite[max(0, edge-_STENCIL+1):].all():
        return result
    if edge < _STENCIL-1 or excess[edge-1] < level:
        result['status'] = 'unresolvedTransition'
        return result

    # Two supported hot bins followed by cool bins locate an outward fall.
    # Use the actual volume-weighted centers, which can differ from bin midpoints.
    fraction = (excess[edge]-level)/(excess[edge]-excess[edge+1])
    bracket = [sourceRadius+edge*radialBin, sourceRadius+(edge+2)*radialBin]
    result.update(status='measured', radius=float(radii[edge]+fraction*(radii[edge+1]-radii[edge])),
                  radialBracket=[float(value) for value in bracket])
    return result


def _measureFront(radius, excess, volume, sourceRadius, limit, radialBin, level):
    fine = _profile(radius, excess, volume, sourceRadius, limit, radialBin)
    coarse = _profile(radius, excess, volume, sourceRadius, limit, 2.*radialBin)
    result = _front(fine, level, sourceRadius, radialBin, limit)
    checks = dict(
        halfThreshold=_front(fine, .5*level, sourceRadius, radialBin, limit),
        doubleThreshold=_front(fine, 2.*level, sourceRadius, radialBin, limit),
        doubleBin=_front(coarse, level, sourceRadius, 2.*radialBin, limit))
    result['sensitivity'] = checks
    brackets = [item['radialBracket'] for item in (result, *checks.values())]
    result['sensitivityInterval'] = (
        [min(bounds[0] for bounds in brackets), max(bounds[1] for bounds in brackets)]
        if all(bounds is not None for bounds in brackets) else None)
    return result


def _axisRatio(directions):
    radius = [directions[key]['radius'] for key in _DIRECTIONS]
    intervals = [directions[key]['sensitivityInterval'] for key in _DIRECTIONS]
    ratio = (sum(radius[:2])/sum(radius[2:]) if all(value is not None for value in radius) else None)
    interval = None
    if all(bounds is not None for bounds in intervals):
        lower, upper = map(list, zip(*intervals, strict=True))
        if sum(lower[2:]) > 0.:
            interval = [sum(lower[:2])/sum(upper[2:]), sum(upper[:2])/sum(lower[2:])]
    return dict(
        parallelRadius=.5*sum(radius[:2]) if all(v is not None for v in radius[:2]) else None,
        perpendicularRadius=.5*sum(radius[2:]) if all(v is not None for v in radius[2:]) else None,
        ratio=ratio, sensitivityInterval=interval)


def blastMetrics(row, *, center, fieldDirection, bounds, radialBin, ambientPressure,
                 relativePressureRise=.1, sourceRadius=0., halfAngleDegrees=12.):
    """Measure the outer specified pressure contour on four signed field axes.

    Supply particle x/y/p arrays and m/rho for volume weighting, or x/y/p
    on a uniform cell-centered grid. Particle and grid arrays may have
    different shapes from one another; each snapshot uses a common shape.
    Bounds are ((xmin, xmax), (ymin, ymax)). Set sourceRadius to exclude the
    initial pressure deposit and choose a common pressure threshold and wedge
    aperture before comparing datasets. The pressure contour locates a front
    proxy, and can differ from the physical jump across a broadened shock.

    The reported radial bracket spans the two crossing bins. The sensitivity
    interval includes changing the pressure excess by factors 1/2 and 2 and
    doubling the bin width. These intervals measure diagnostic sensitivity,
    are conditional on wedge aperture, and carry no statistical coverage.
    A clipped wedge or inadequate transition support can leave a null radius.
    """
    center = np.asarray(center, dtype=float)
    field = np.asarray(fieldDirection, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if (center.shape != (2,) or field.shape != (2,) or bounds.shape != (2, 2)
            or not np.isfinite(center).all() or not np.isfinite(field).all()
            or not np.any(field) or not np.isfinite(bounds).all()
            or np.any(center <= bounds[:, 0]) or np.any(center >= bounds[:, 1])):
        raise ValueError('Expected finite bounds, an interior center and a nonzero in-plane field direction')
    controls = (radialBin, ambientPressure, relativePressureRise, sourceRadius, halfAngleDegrees)
    if (not np.isfinite(controls).all() or min(controls[:3]) <= 0.
            or sourceRadius < 0. or not 0. < halfAngleDegrees < 45.):
        raise ValueError('Expected positive bin, ambient pressure and pressure rise, source radius ≥ 0 and aperture < 45°')

    names = ('x', 'y', 'p', 'm', 'rho') if 'm' in row else ('x', 'y', 'p')
    arrays = {key: np.asarray(row[key], dtype=float) for key in names}
    x, y, pressure = [arrays[key].ravel() for key in ('x', 'y', 'p')]
    if (not x.size or any(values.shape != arrays['x'].shape or not np.isfinite(values).all()
                          for values in arrays.values())
            or any(np.any(arrays[key] <= 0.) for key in names[2:])):
        raise ValueError('Expected matching finite array data and positive pressure, mass and density')
    if np.any((x < bounds[0, 0]) | (x > bounds[0, 1]) | (y < bounds[1, 0]) | (y > bounds[1, 1])):
        raise ValueError('Expected evaluation samples inside the declared bounds')
    if 'm' in arrays:
        volume = (arrays['m']/arrays['rho']).ravel()
    else:
        volume = np.ones_like(x)
    time = float(row['time']) if 'time' in row else None
    if time is not None and not np.isfinite(time):
        raise ValueError('Expected a finite snapshot time')

    dx, dy = x-center[0], y-center[1]
    radius, angle = np.hypot(dx, dy), np.arctan2(dy, dx)
    excess = pressure/ambientPressure-1.
    theta = float(np.arctan2(field[1], field[0]))
    halfAngle = np.deg2rad(halfAngleDegrees)
    directions = {}
    for name, axis in zip(_DIRECTIONS, (theta, theta+np.pi, theta+np.pi/2, theta-np.pi/2), strict=True):
        limit = _wedgeLimit(center, bounds, axis, halfAngle)
        within = (np.abs((angle-axis+np.pi) % (2*np.pi)-np.pi) <= halfAngle) & (radius > 0.)
        directions[name] = _measureFront(radius[within], excess[within], volume[within], sourceRadius,
                                         limit, radialBin, relativePressureRise)
    return dict(time=time, settings=dict(center=center.tolist(), bounds=bounds.tolist(), fieldAngle=theta,
                                        halfAngleDegrees=halfAngleDegrees, ambientPressure=ambientPressure,
                                        relativePressureRise=relativePressureRise, sourceRadius=sourceRadius),
                directions=directions, anisotropy=_axisRatio(directions))


def _difference(reference, candidate, key):
    expected, actual = reference[key], candidate[key]
    refInterval = reference['sensitivityInterval']
    candidateInterval = candidate['sensitivityInterval']
    return dict(delta=actual-expected if None not in (expected, actual) else None,
                sensitivityInterval=[candidateInterval[0]-refInterval[1],
                                     candidateInterval[1]-refInterval[0]]
                if refInterval is not None and candidateInterval is not None else None)


def compareBlast(reference, candidate):
    """Compare measured contours against a matching reference snapshot."""
    if reference['settings'] != candidate['settings'] or reference['time'] != candidate['time']:
        raise ValueError('Expected matched time, bounds, axes and pressure-contour settings')
    directions = {}
    for name in _DIRECTIONS:
        left, right = reference['directions'][name], candidate['directions'][name]
        directions[name] = dict(referenceStatus=left['status'], candidateStatus=right['status'],
                                **_difference(left, right, 'radius'))
    return dict(time=reference['time'], directions=directions,
                anisotropy=_difference(reference['anisotropy'], candidate['anisotropy'], 'ratio'))
