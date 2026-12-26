"""Offline diagnostics on the two solvers' scheduled NDSPMHD dumps."""

import json

import numpy as np

from nd21_2d_reference import LOOP, WAVE
from nd21_jump import PRIMITIVES, plateauMeans
from nd21_loop_scores import loopProfiles
from nd21_reference import RYU
from nd21_riemann import FIELDS as CONSERVED, REVISION, _conservedAndFlux
from validate_nd21_2d import waveError


CASES = {'mshk3': RYU, 'mstable': WAVE, 'jadvect': LOOP}
VELOCITY = ('vx', 'vy', 'vz')
FIELD = ('Bx', 'By', 'Bz')

# mshk3 from nd21_riemann.extract, SPLASH revision REVISION. The seven
# speeds and eight constant states follow the released Ryu–Jones .shk.
RYU_DECK_SHA256 = '0d36e3ae15b4c2eb576aa57907081b8194fc37569a33afe56349a22fc113f9ca'
RYU_SPEED = np.array((-0.957839794377, 0.143728442203, 0.259690985333,
                      0.575383304296, 0.902124030233, 1.02745243143, 2.26378753419))
RYU_NAMES = ('leftFast', 'leftRotational', 'leftSlow', 'contact',
             'rightSlow', 'rightRotational', 'rightFast')
RYU_STATES = np.array([
    (1.08, .95, 1.2, .01, .5, .5641896, 1.015541, .5641896),
    (1.49033702045, 1.65576999735, .605878308275, .112350723021, .556861528467, .5641896, 1.43831550731, .799064391041),
    (1.49033702045, 1.65576999735, .605878308275, .221567092813, .301249747302, .5641896, 1.57164615286, .487015163813),
    (1.63429945044, 1.93167175258, .575383304296, .0476006511804, .247341750953, .5641896, 1.412558654, .437717792279),
    (1.47345312385, 1.93167175258, .575383304295, .0476006511765, .247341750952, .5641896, 1.412558654, .437717792279),
    (1.30895069574, 1.5843661814, .534320151226, -.184106866312, .175541190514, .5641896, 1.61028049309, .498987012247),
    (1.30895069574, 1.5843661814, .534320151226, -.0945716338368, -.0472858252996, .5641896, 1.50784378589, .753922026576),
    (1., 1., 0., 0., 0., .5641896, 1.128379, .5641896),
])


def _readDumps(dumps, planar):
    time = np.asarray(dumps['time'], dtype=float)
    if (time.ndim != 1 or time.size == 0 or time[0] != 0.
            or not np.isfinite(time).all() or np.any(np.diff(time) <= 0.)):
        raise ValueError('Expected ordered output times beginning at zero')
    x = np.asarray(dumps['x'])
    if x.ndim != 2 or x.shape[0] != time.size or x.shape[1] < 2:
        raise ValueError('Expected a particle array for every output time')
    names = ['x', 'm', 'rho', 'h', 'u', 'p', 'alphaB', *VELOCITY, *FIELD]
    if planar:
        names.append('y')
    names.extend(key for key in ('kind', 'divB') if key in dumps)
    arrays = {key: np.asarray(dumps[key], dtype=float) for key in names}
    for key, values in arrays.items():
        if values.shape != x.shape or not np.isfinite(values).all():
            raise ValueError(f'Expected finite particle values for {key}')
    if any((arrays[key] <= 0.).any() for key in ('m', 'rho', 'h', 'u', 'p')):
        raise ValueError('Expected positive mass, density, smoothing length, internal energy and pressure')
    return dict(arrays, time=time)


def _distribution(values):
    p05, median, p95, p99 = np.quantile(values, [.05, .5, .95, .99])
    return dict(min=float(values.min()), p05=float(p05), median=float(median), p95=float(p95),
                p99=float(p99), max=float(values.max()), mean=float(values.mean()))


def _budget(dumps, gamma):
    mass, rho = dumps['m'], dumps['rho']
    volume = mass / rho
    fieldSquared = sum(dumps[key]**2 for key in FIELD)
    speedSquared = sum(dumps[key]**2 for key in VELOCITY)
    thermal = np.sum(mass*dumps['u'], axis=1)
    magnetic = .5*np.sum(volume*fieldSquared, axis=1)
    kinetic = .5*np.sum(mass*speedSquared, axis=1)
    total = thermal + magnetic + kinetic
    entropy = np.sum(mass*(np.log(dumps['p']) - gamma*np.log(rho)), axis=1)
    momentum = np.stack([np.sum(mass*dumps[k], axis=1) for k in VELOCITY], axis=1)
    if 'divB' in dumps:
        scaledDiv = dumps['h'] * np.abs(dumps['divB'])
        numerator = np.sum(volume*scaledDiv**2, axis=1)
    history = []
    for i, time in enumerate(dumps['time']):
        mobile = dumps['kind'][i] == 0 if 'kind' in dumps else np.ones(mass.shape[1], dtype=bool)
        history.append(dict(
            time=float(time), thermalEnergy=float(thermal[i]), magneticEnergy=float(magnetic[i]),
            kineticEnergy=float(kinetic[i]), totalEnergy=float(total[i]),
            thermalEnergyChange=float(thermal[i]-thermal[0]),
            magneticEnergyChange=float(magnetic[i]-magnetic[0]),
            relativeEnergyChange=float(total[i]/total[0]-1.),
            mass=float(mass[i].sum()), momentumChange=(momentum[i]-momentum[0]).tolist(),
            entropyChange=float(entropy[i]-entropy[0]), minRho=float(rho[i].min()),
            minU=float(dumps['u'][i].min()), minP=float(dumps['p'][i].min()),
            alphaB=_distribution(dumps['alphaB'][i, mobile]),
            divergenceRMS=(float(np.sqrt(numerator[i]/(2.*magnetic[i])))
                           if 'divB' in dumps and magnetic[i] > 0. else None),
            maxAbsDivB=float(np.abs(dumps['divB'][i]).max()) if 'divB' in dumps else None))
    return history


def _crossings(x, progress, level):
    index = np.flatnonzero((progress[:-1] < level) & (progress[1:] >= level))
    return x[index] + (level-progress[index])*(x[index+1]-x[index])/(progress[index+1]-progress[index])


def _width(row, value, idealJump, measured, scatter, left, right, expected):
    """Interpolate 10–90% crossings between usable measured plateaus."""
    lo, hi = measured
    jump = hi - lo
    if jump < .5*idealJump or max(scatter) > .2*jump:
        return None
    x = row['x']
    within = (x >= left) & (x <= right)
    x = x[within]
    progress = (value[within] - lo) / jump
    centers = _crossings(x, progress, .5)
    if not centers.size:
        return None
    center = centers[np.abs(centers-expected).argmin()]
    lows = _crossings(x, progress, .1)
    highs = _crossings(x, progress, .9)
    lows, highs = lows[lows < center], highs[highs > center]
    if not lows.size or not highs.size:
        return None
    width = highs[0] - lows[-1]
    return dict(width=float(width), widthOverH=float(width/np.interp(center, row['x'], row['h'])),
                center=float(center), positionError=float(center-expected), halfCrossings=int(centers.size),
                undershootFraction=float(max(0., -progress.min())),
                overshootFraction=float(max(0., progress.max()-1.)))


def _idealMaterialFlux():
    # Left-minus-right boundary flux on the interval moving with its end
    # particles. Removing advective energy leaves magnetic and pressure work.
    profile = dict(zip(PRIMITIVES, RYU_STATES[[0, -1]].T, strict=True))
    profile['u'] = profile['p']/((RYU.gamma-1.)*profile['rho'])
    conserved, flux = _conservedAndFlux(profile)
    movingFlux = flux - profile['vx']*conserved
    return movingFlux[:, 0] - movingFlux[:, 1]


def _shockFronts(row):
    time, x = row['time'], row['x']
    if time == 0.:
        return {}
    locations = time * RYU_SPEED
    bounds = np.r_[max(x[0], -.49), locations, min(x[-1], .49)]
    fronts = {}
    for i, (name, location, speed) in enumerate(zip(RYU_NAMES, locations, RYU_SPEED, strict=True)):
        intervals = zip(bounds[i:i+2], bounds[i+1:i+3], strict=True)
        windows = [(float(a+.30*(b-a)), float(a+.70*(b-a))) for a, b in intervals]
        front = dict(expectedPosition=float(location), idealSpeed=float(speed), plateaus=None,
                     densityWidth=None, transverseFieldWidth=None)
        fronts[name] = front
        if any(np.count_nonzero((x >= lo) & (x <= hi)) < 3 for lo, hi in windows):
            continue
        averages, scatter = zip(*(plateauMeans(row, window, samples=256) for window in windows), strict=True)
        values = {k: np.array([side[k] for side in averages]) for k in PRIMITIVES}
        values['u'] = values['p']/((RYU.gamma - 1.)*values['rho'])
        conserved, flux = _conservedAndFlux(values)
        # Ideal propagation speed is independent of the measured plateaus.
        movingFlux = flux - speed*conserved
        fluxError = np.diff(movingFlux, axis=1)[:, 0]
        reference = RYU_STATES[i:i+2]
        densityJump = reference[1, 0] - reference[0, 0]
        deltaField = reference[1, -2:] - reference[0, -2:]
        entropy = np.log(values['p']) - RYU.gamma*np.log(values['rho'])
        massDirection = np.sign(reference[0, 2]-speed)
        front['plateaus'] = dict(windows=windows, measured=averages, scatter=scatter,
                                 idealStateError=(np.stack([values[k] for k in PRIMITIVES], axis=1)-reference).tolist(),
                                 fluxResidual=dict(zip(CONSERVED, fluxError.tolist(), strict=True)),
                                 normalFieldJump=float(values['Bx'][1]-values['Bx'][0]),
                                 entropyRightMinusLeft=float(entropy[1]-entropy[0]),
                                 entropyDownstreamMinusUpstream=(None if name == 'contact'
                                                                 else float(massDirection*(entropy[1]-entropy[0]))))
        left, right = [sum(window)*.5 for window in windows]
        if abs(densityJump) > 1.e-6:
            direction = np.sign(densityJump)
            front['densityWidth'] = _width(row, direction*row['rho'], abs(densityJump),
                                           direction*values['rho'], [side['rho'] for side in scatter],
                                           left, right, location)
        fieldJump = np.linalg.norm(deltaField)
        if fieldJump > 1.e-6:
            dy, dz = deltaField/fieldJump
            front['transverseFieldWidth'] = _width(
                row, dy*row['By'] + dz*row['Bz'], fieldJump, dy*values['By'] + dz*values['Bz'],
                [abs(dy)*side['By'] + abs(dz)*side['Bz'] for side in scatter], left, right, location)
    return fronts


def initialSource(public, trace, switch):
    """Check the release source using each solver's own initial compression.

    The three switched controls start at zero, so the decay term vanishes.
    Use the same archived curl and divergence to isolate compression effects.
    """
    mobile = public['kind'][0] == 0
    rho = trace['rho'][0, mobile]
    drho = trace['drho'][0, mobile]
    measured = trace['dalphaB'][0, mobile]
    if switch not in (1, 2, 3) or np.any(trace['alphaB'][0, mobile] != 0.):
        raise ValueError('Expected a switched zero-floor control')
    curl = np.sqrt(sum(public[k][0, mobile]**2 for k in ('curlX', 'curlY', 'curlZ')))
    indicator = np.maximum(curl, 10.*np.abs(public['divB'][0, mobile]))/np.sqrt(rho)
    expected = indicator
    if switch == 2:
        expected = 2.*indicator
    elif switch == 3:
        expected = np.sqrt(2.*indicator*np.maximum(drho/rho, 0.))
    return dict(peakRate=float(np.abs(measured).max()),
                maxReconstructionError=float(np.abs(measured-expected).max()),
                maxCompression=float(np.maximum(drho/rho, 0.).max()))


def resistivityMetrics(case, dumps):
    """Return JSON diagnostics for one solver's accepted output snapshots.

    Thermal and entropy changes include all terms present in the trajectory.
    AlphaB statistics count mobile particles and divergence uses volume weights.
    A shock width is null when there is no physical jump in that field or the
    sampled data cannot establish both plateau values and a 10–90% crossing.
    """
    deck = CASES[case]
    data = _readDumps(dumps, planar=case != 'mshk3')
    history = _budget(data, deck.gamma)
    result = dict(case=case, history=history, final=history[-1])
    if case == 'mshk3':
        result.update(primitiveOrder=list(PRIMITIVES), shockReferenceRevision=REVISION,
                      shockReferenceDeckSHA256=RYU_DECK_SHA256)
        materialFlux = _idealMaterialFlux()
    if case == 'jadvect':
        if 'divB' not in data:
            raise ValueError('Current loop diagnostics require divB')
        magnetic = np.array([row['magneticEnergy'] for row in history])
        if magnetic[0] <= 0.:
            raise ValueError('Expected a magnetized initial current loop')
        valid = magnetic > 0.
        loop = iter(loopProfiles({k: v[valid] for k, v in data.items()}, deck))
    for i, item in enumerate(history):
        row = {key: values[i] for key, values in data.items()}
        if case == 'mshk3':
            order = np.argsort(row['x'], kind='stable')
            sortedRow = {k: v[order] for k, v in row.items() if k != 'time'}
            item['fronts'] = _shockFronts(dict(sortedRow, time=row['time']))
            item['maxNormalFieldError'] = float(np.abs(row['Bx']-deck.bx).max())
            correction = row['time']*materialFlux
            item['idealBoundaryWork'] = float(correction[-1])
            item['relativeEnergyResidual'] = float(
                item['relativeEnergyChange'] - correction[-1]/history[0]['totalEnergy'])
            item['momentumResidual'] = (item['momentumChange'] - correction[1:4]).tolist()
        elif case == 'mstable':
            item['wave'] = waveError(row)
            initial = history[0]['wave']
            for key, measure in item['wave'].items():
                amplitude = initial[key]['amplitude']
                measure['amplitudeRetention'] = measure['amplitude']/amplitude if amplitude else None
        else:
            item['loop'] = next(loop) if valid[i] else None
            item['magneticEnergyRetention'] = float(magnetic[i]/magnetic[0])
    # Reject broken arithmetic at the diagnostic boundary, before report assembly.
    json.dumps(result, allow_nan=False)
    return result
