"""Rankine–Hugoniot checks on resolved 1D ideal-MHD shock plateaus."""

import numpy as np


PRIMITIVES = ('rho', 'p', 'vx', 'vy', 'vz', 'Bx', 'By', 'Bz')
JUMPS = ('mass', 'Bx', 'inductionY', 'inductionZ', 'momentumX', 'momentumY', 'momentumZ')


def plateauMeans(profile, window, *, samples=4096):
    """Return primitive means and standard deviations on a uniform window grid."""
    x = np.asarray(profile['x'])
    low, high = window
    if samples < 2 or x.ndim != 1 or x.size < 2 or not np.isfinite(x).all() or np.any(np.diff(x) < 0):
        raise ValueError('Need an ordered profile and at least two window samples')
    if not x[0] <= low < high <= x[-1]:
        raise ValueError('Window must be contained in the profile')
    points = low + (np.arange(samples) + 0.5) * ((high - low) / samples)
    values = np.stack([np.interp(points, x, profile[name]) for name in PRIMITIVES])
    if not np.isfinite(values).all():
        raise ValueError('Non-finite plateau')
    return dict(zip(PRIMITIVES, values.mean(axis=1), strict=True)), dict(
        zip(PRIMITIVES, values.std(axis=1), strict=True))


def _state(primitive):
    state = np.array([primitive[name] for name in PRIMITIVES])
    if state.shape != (len(PRIMITIVES),) or not np.isfinite(state).all() or min(state[:2]) <= 0.:
        raise ValueError('Need one finite plateau with positive density and pressure')
    return state


def _flux(state, speed, mu):
    rho, p, vx, vy, vz, bx, by, bz = state
    u = vx - speed
    j = rho * u
    # Momentum and induction in the shock frame, plus the continuity of
    # normal B. See Stone et al. 2008, equations (1), (2) and (4).
    return np.array((j, bx, u * by - bx * vy, u * bz - bx * vz,
                     j * u + p + (by**2 + bz**2 - bx**2) / (2 * mu),
                     j * vy - bx * by / mu, j * vz - bx * bz / mu))


def shockJump(upstream, downstream, *, mu=1., speed=None):
    """Return signed downstream-minus-upstream jumps.

    The default speed closes mass by construction. Supply an independently
    measured speed to assess the mass error as well. Relative residuals use
    the larger of the two flux magnitudes for each component.
    """
    before, after = _state(upstream), _state(downstream)
    if not np.isfinite(mu) or mu <= 0.:
        raise ValueError('Need positive magnetic permeability')
    inferred = speed is None
    if inferred:
        rhoJump = after[0] - before[0]
        if abs(rhoJump) <= 1e-12 * max(before[0], after[0]):
            raise ValueError('Cannot infer a shock speed without a density jump')
        speed = (after[0] * after[2] - before[0] * before[2]) / rhoJump
    if not np.isfinite(speed):
        raise ValueError('Shock speed must be finite')
    up, down = _flux(before, speed, mu), _flux(after, speed, mu)
    residual = down - up
    scale = np.maximum(np.abs(up), np.abs(down))
    fraction = np.divide(residual, scale, out=np.zeros_like(residual), where=scale > 0.)
    uDown = after[2] - speed
    # Express measured minus flux-consistent downstream B_t, with the
    # other measured quantities held fixed.
    transverseError = None if uDown == 0. else tuple(residual[2:4] / uDown)
    return dict(speed=float(speed), massFitted=inferred,
                upstream=dict(zip(JUMPS, up, strict=True)), downstream=dict(zip(JUMPS, down, strict=True)),
                residual=dict(zip(JUMPS, residual, strict=True)),
                relativeResidual=dict(zip(JUMPS, fraction, strict=True)),
                transverseFieldError=transverseError)


def trackShock(times, positions, densities, window, crossing):
    """Fit the speed of one density-contour crossing over chosen output times."""
    times, positions, densities = map(np.asarray, (times, positions, densities))
    if (times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0.)
            or positions.ndim != 2 or positions.shape != densities.shape
            or positions.shape[0] != times.size):
        raise ValueError('Need matching ordered snapshots')
    low, high = window
    if not low < high or not np.isfinite(crossing) or not all(
        np.isfinite(values).all() for values in (times, positions, densities)
    ):
        raise ValueError('Need a proper tracking window and finite snapshots')
    front = []
    for x, density in zip(positions, densities, strict=True):
        inside = (x >= low) & (x <= high)
        r = density - crossing
        signChange = np.signbit(r[1:]) != np.signbit(r[:-1])
        indices = np.flatnonzero(inside[1:] & inside[:-1] & signChange)
        if indices.size != 1:
            raise ValueError('Need a single density crossing inside the tracking window')
        i, = indices
        front.append(x[i] - r[i] * (x[i + 1] - x[i]) / (r[i + 1] - r[i]))
    front = np.asarray(front)
    fit = np.polyfit(times, front, 1)
    return dict(speed=float(fit[0]), position=front,
                positionFitRMS=float(np.sqrt(np.mean((front - np.polyval(fit, times))**2))))
