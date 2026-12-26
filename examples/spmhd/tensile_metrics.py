"""Offline geometry and force diagnostics for the NDSPMHD tensile fixtures.

The force comparison follows the interpretation of Fig. 12 and Eq. (129) in
Price (2012), https://arxiv.org/abs/1012.1885. The ideal wave follows
Price & Monaghan (2005), sec. 7.3, https://arxiv.org/abs/astro-ph/0509083,
with the propagation sign in the v2.1 mstable/munstable setup.
"""

import numpy as np
from scipy.spatial import cKDTree

from nd21_2d_frames import divergence, wavePhase
from nd21_2d_reference import GAMMA
from validate_nd21_2d import FIELD, VELOCITY, waveError


_RATE = ('dvx', 'dvy', 'dvz')
_WAVE_AXIS = np.array((np.sqrt(.75), .5, 0.))
_WAVE_TRANSVERSE = np.array((-.5, np.sqrt(.75), 0.))
_VERTICAL = np.array((0., 0., 1.))
_X = np.array((1., 0., 0.))
_WAVE_AMPLITUDE = .1
_WAVE_ACCELERATION = 2.*np.pi*_WAVE_AMPLITUDE
_SEED_AMPLITUDE_OVER_PSEP = .01


def _times(dumps):
    time = np.asarray(dumps['time'], dtype=float)
    if (time.ndim != 1 or len(time) == 0 or time[0] != 0. or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0.)):
        raise ValueError('Expected accepted output times starting at zero in strict order')
    return time


def commonOutputs(*dumps):
    """Select snapshots present at exactly the same physical times in every series."""
    if not dumps:
        raise ValueError('Expected at least one output series')
    clocks = [_times(series) for series in dumps]
    common = clocks[0]
    for time in clocks[1:]:
        common = np.intersect1d(common, time, assume_unique=True)
    return tuple(
        {key: np.asarray(value)[np.searchsorted(time, common)] for key, value in series.items()}
        for series, time in zip(dumps, clocks, strict=True)
    )


def _minimumImage(delta, length):
    return delta - length*np.rint(delta/length)


def _weightedRMS(values, weights):
    return float(np.sqrt(weights @ (values**2)))


def _distribution(position, bounds, psep, axis):
    length = bounds[1]-bounds[0]
    # Remap twice to handle modulo rounding a just-negative number to L.
    wrapped = np.remainder(np.remainder(position-bounds[0], length), length)
    tree = cKDTree(wrapped, boxsize=length)
    distance, neighbor = tree.query(wrapped, k=3)
    # With coincident particles, the self index can appear anywhere or be
    # absent from the returned three. Keep the two nearest other particles.
    distance[neighbor == np.arange(len(position))[:, None]] = np.inf
    order = np.argsort(distance, axis=1, kind='stable')[:, :2]
    nearest, second = np.take_along_axis(distance, order, axis=1).T
    nearestIndex = np.take_along_axis(neighbor, order[:, :1], axis=1)[:, 0]

    # Use the existing dx/2 pairing convention. A second neighbor at the
    # same radius distinguishes crowded groups from isolated close pairs.
    paired = nearest < .5*psep
    crowd = second < .5*psep
    count = tree.query_ball_point(wrapped, 1.5*psep, return_length=True)-1
    p01, p05, p50 = np.quantile(nearest/psep, (.01, .05, .5))
    directionDefined = paired & (nearest > 0.)
    direction = _minimumImage(wrapped[nearestIndex[directionDefined]]-wrapped[directionDefined], length)
    if directionDefined.any():
        cosine = (direction @ axis[:2])/nearest[directionDefined]
        alignment = float(np.mean(np.clip(cosine, -1., 1.)**2))
    else:
        alignment = None
    # A wholly isolated distribution has zero mean neighbor count.
    return dict(
        nnDistMin=float(nearest.min()/psep), nnDistP01=float(p01), nnDistP05=float(p05),
        nnDistMedian=float(p50), pairedFraction=float(paired.mean()),
        crowdedFraction=float(crowd.mean()), coincidentFraction=float((nearest == 0.).mean()),
        voidFraction=float((nearest > 1.5*psep).mean()),
        neighbourCountMean=float(count.mean()),
        neighbourCountCV=float(count.std()/count.mean()) if count.any() else None,
        pairedBackgroundAlignmentCosSquared=alignment,
    )


def _observedOnset(history, key):
    for i, row in enumerate(history):
        if row[key] > 0.:
            return dict(previousOutputTime=history[i-1]['time'] if i else None,
                        firstOutputTime=row['time'], fraction=row[key])
    return None


def _peak(history, key, *, minimum=False):
    best = (min if minimum else max)(history, key=lambda row: row[key])
    return dict(time=best['time'], value=best[key])


def _stateMetrics(row, weights, axis, gamma):
    velocity = np.column_stack([row[k] for k in VELOCITY])
    field = np.column_stack([row[k] for k in FIELD])
    rho, u = row['rho'], row['u']
    pressure = (gamma-1.)*rho*u
    speed = np.linalg.norm(velocity, axis=1)
    b2 = np.sum(field**2, axis=1)
    return dict(
        minRho=float(rho.min()), minP=float(pressure.min()), minU=float(u.min()),
        densityRMSFromOne=_weightedRMS(rho-1., weights),
        velocityRMS=_weightedRMS(speed, weights), maxSpeed=float(speed.max()),
        backgroundParallelVelocityRMS=_weightedRMS(velocity @ axis, weights),
        momentum=tuple(float(v) for v in row['m'] @ velocity),
        kineticEnergy=float(.5*(row['m'] @ speed**2)),
        thermalEnergy=float(row['m'] @ u),
        magneticEnergy=float(.5*((row['m']/rho) @ b2)),
        specificEntropy=float(weights @ (np.log((gamma-1.)*u)+(1.-gamma)*np.log(rho))),
    )


def _projectedAcceleration(row, weights, axis, wave):
    measured = np.column_stack([row[key] for key in _RATE])
    field = np.column_stack([row[key] for key in FIELD])
    norm = np.linalg.norm(field, axis=1)
    valid = norm > 0.
    exact = np.zeros_like(measured)
    if wave:
        # The exact v.n is zero, so v.grad(phase)=0 and the material
        # acceleration is the partial time derivative of the transverse wave.
        phase = wavePhase(row)
        exact = _WAVE_ACCELERATION*(np.cos(phase)[:, None]*_WAVE_TRANSVERSE
                                    - np.sin(phase)[:, None]*_VERTICAL)
    residual = measured-exact
    result = dict(backgroundParallelRMS=_weightedRMS(measured @ axis, weights),
                  backgroundParallelMax=float(np.max(abs(measured @ axis))),
                  vectorResidualRMS=_weightedRMS(np.linalg.norm(residual, axis=1), weights),
                  localFieldDefinedMassFraction=float(weights[valid].sum()))
    if valid.any():
        direction = field[valid]/norm[valid, None]
        proj = np.sum(residual[valid]*direction, axis=1)
        result['localFieldParallelResidualRMS'] = _weightedRMS(proj, weights[valid]/weights[valid].sum())
    else:
        result['localFieldParallelResidualRMS'] = None
    if wave:
        result['backgroundParallelRMSOverExactWaveRMS'] = result['backgroundParallelRMS']/_WAVE_ACCELERATION
        result['vectorResidualRMSOverExactWaveRMS'] = result['vectorResidualRMS']/_WAVE_ACCELERATION
    return result


def tensileMetrics(dumps, bounds, psep, *, wave=False, gamma=GAMMA, columns=None):
    """Summarize a periodic wave or uniform equilibrium on accepted output times.

    Pass one row per accepted output with physical B and stable particle order.
    Optional dvx/dvy/dvz are retained rates, typically evaluated at a predictor.
    Their residual against the analytic accepted-state wave can include a stage
    offset. The interval-average background-parallel acceleration from accepted
    velocities has no such offset and has zero analytic reference in both cases.

    Optional zero-based column labels resolve the imposed x-alternating mode of
    the equilibrium. Displacements are accumulated by minimum-image increments
    and require motion under half a box per output interval. Seed displacements
    are reported relative to the starting snapshot in units of the 0.01 psep
    perturbation, also when measuring the seeded mode of the ordered control.
    """
    time = _times(dumps)
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0])
            or not np.isfinite(psep) or psep <= 0. or not np.isfinite(gamma) or gamma <= 1.):
        raise ValueError('Invalid periodic bounds, spacing or adiabatic index')

    data = {key: np.asarray(dumps[key], dtype=float)
            for key in ('x', 'y', 'm', 'rho', 'u', *VELOCITY, *FIELD)}
    haveRates = all(key in dumps for key in _RATE)
    haveDiv = all(key in dumps for key in ('h', 'divB'))
    if haveRates:
        data.update({key: np.asarray(dumps[key], dtype=float) for key in _RATE})
    if haveDiv:
        data.update({key: np.asarray(dumps[key], dtype=float) for key in ('h', 'divB')})
    shape = data['x'].shape
    if (len(shape) != 2 or shape[0] != len(time) or shape[1] < 3
            or any(value.shape != shape or not np.isfinite(value).all() for value in data.values())):
        raise ValueError('Expected finite accepted particle fields of matching shape')
    if (any(np.any(data[key] <= 0.) for key in ('m', 'rho', 'u'))
            or not np.all(data['m'] == data['m'][0])):
        raise ValueError('Expected constant positive particle masses and positive density and thermal energy')
    weights = data['m'][0]/data['m'][0].sum()
    axis = _WAVE_AXIS if wave else _X
    seedShape = None
    if columns is not None:
        columns = np.asarray(columns)
        if (wave or columns.shape != (shape[1],) or columns.dtype.kind not in 'iu'
                or np.any(columns < 0) or np.unique(columns%2).size != 2):
            raise ValueError('Expected even and odd zero-based column labels for the uniform companion')
        seedShape = 1.-2.*(columns%2)
        seedShape -= weights @ seedShape
        seedShape *= weights/(weights @ seedShape**2)
        displacement = np.zeros(shape[1])

    energyKeys = ('kineticEnergy', 'thermalEnergy', 'magneticEnergy')
    history = []
    for i, t in enumerate(time):
        row = {key: values[i] for key, values in data.items()}
        row['time'] = float(t)
        point = dict(time=float(t), **_stateMetrics(row, weights, axis, gamma))
        point.update(_distribution(np.column_stack((row['x'], row['y'])), bounds, psep, axis))
        initial = history[0] if history else point
        energy0 = sum(initial[key] for key in energyKeys)
        point['energyChange'] = float(sum(point[key]-initial[key] for key in energyKeys)/energy0)
        point['momentumChangeNorm'] = float(np.linalg.norm(np.subtract(point['momentum'], initial['momentum'])))
        point['specificEntropyChange'] = point['specificEntropy']-initial['specificEntropy']
        point['backgroundParallelIntervalAccelerationRMS'] = None
        if history:
            dv = np.column_stack([row[key]-data[key][i-1] for key in VELOCITY])
            point['backgroundParallelIntervalAccelerationRMS'] = _weightedRMS((dv @ axis)/(t-time[i-1]), weights)
        if haveRates:
            point['retainedAcceleration'] = _projectedAcceleration(row, weights, axis, wave)
        if haveDiv:
            point['releaseDivergenceRMS'] = _weightedRMS(divergence(row), weights)
        if wave:
            point['wave'] = waveError(row)
        else:
            point['fieldRMSFromUniform'] = _weightedRMS(
                np.linalg.norm(np.column_stack([row[key] for key in FIELD])-_X, axis=1), weights)
        if seedShape is not None:
            if history:
                displacement += _minimumImage(row['x']-data['x'][i-1], bounds[1, 0]-bounds[0, 0])
            point['seedDisplacementChangeOverInitialPerturbation'] = float(
                (seedShape @ displacement)/(_SEED_AMPLITUDE_OVER_PSEP*psep))
            point['seedVelocity'] = float(seedShape @ row['vx'])
            if haveRates:
                point['retainedSeedAcceleration'] = float(seedShape @ row['dvx'])
        history.append(point)

    return dict(
        psep=float(psep), pairingRadiusOverPsep=.5, countRadiusOverPsep=1.5,
        firstObservedPaired=_observedOnset(history, 'pairedFraction'),
        firstObservedCrowded=_observedOnset(history, 'crowdedFraction'),
        minimumNearestP01=_peak(history, 'nnDistP01', minimum=True),
        peakPairedFraction=_peak(history, 'pairedFraction'),
        peakCrowdedFraction=_peak(history, 'crowdedFraction'),
        peakBackgroundParallelVelocityRMS=_peak(history, 'backgroundParallelVelocityRMS'),
        peakMomentumChangeNorm=_peak(history, 'momentumChangeNorm'),
        peakAbsoluteEnergyChange=float(max(abs(row['energyChange']) for row in history)),
        exactWaveAccelerationRMS=float(_WAVE_ACCELERATION) if wave else None,
        history=history,
    )


def waveSensitivity(original, candidate, perturbed, deck):
    """Measure divergence from identical release outputs, with no new gate."""
    from nd21_2d_sensitivity import verifyPerturbation

    verifyPerturbation(original, perturbed)
    if any(not np.array_equal(d['time'], deck.times) for d in (original, candidate, perturbed)):
        raise ValueError('Sensitivity control requires all original wave outputs')

    def separation(dumps):
        length = deck.bounds[1]-deck.bounds[0]
        delta = np.stack([dumps[k]-original[k] for k in ('x', 'y')], axis=-1)
        distance = np.linalg.norm(_minimumImage(delta, length), axis=-1)
        return dict(meanDistanceOverPsep=(distance.mean(axis=1)/deck.psep).tolist(),
                    maxDistanceOverPsep=(distance.max(axis=1)/deck.psep).tolist(),
                    densityMAE=np.abs(dumps['rho']-original['rho']).mean(axis=1).tolist())

    return dict(time=deck.times.tolist(), warpSPH=separation(candidate), oneUlp=separation(perturbed),
                control=tensileMetrics(perturbed, deck.bounds, deck.psep, wave=True, gamma=deck.gamma))
