"""Offline diagnostics for the v2.1 sharp double shear and static contact."""

import numpy as np


INTERFACES = dict(lower=-.25, upper=.25)
MODE = 6
WAVENUMBER = 2. * np.pi * MODE  # Unit periodic box.
TOTAL_PRESSURE = 2.625


def _periodicDistance(y, center):
    delta = y - center
    return delta - np.rint(delta)


def _layerSelections(y):
    lower = y < 0.
    return dict(lower=lower, upper=~lower)


def _coefficient(weight, signal):
    denominator = float(weight.sum())
    if denominator == 0.:
        return None
    return complex(2. * np.dot(weight, signal) / denominator), denominator


def _amplitude(coefficient):
    if coefficient is None:
        return None
    value, weight = coefficient
    return dict(amplitude=abs(value), phaseRadians=float(np.angle(value)) if value else None,
                cosine=value.real, sine=value.imag, weight=weight)


def _khProfile(row):
    # McNally, Lyra & Passy (2012), doi:10.1088/0067-0049/201/2/18,
    # Eqs. 14–17 with quadrature area m/rho and the seed wavenumber.
    # Varying row density changes this quadrature area. The factor of two
    # returns the amplitude of a pure sinusoid on a uniform periodic grid.
    weights = row['m'] / row['rho']
    signal = row['vy'] * np.exp(1j * WAVENUMBER * (row['x'] + .5))
    values = {}
    for name, selected in _layerSelections(row['y']).items():
        distance = _periodicDistance(row['y'][selected], INTERFACES[name])
        window = weights[selected] * np.exp(-WAVENUMBER * np.abs(distance))
        values[name] = _coefficient(window, signal[selected])
    lower, upper = values.values()
    # The initial upper interface is seeded with the opposite sign. Combine
    # signed complex coefficients before taking the amplitude.
    combined = None
    if lower is not None and upper is not None:
        a, wa = lower
        b, wb = upper
        combined = (wa * a - wb * b) / (wa + wb), wa + wb
    values['combined'] = combined
    speedSquared = row['vy']**2
    return dict(mode={key: _amplitude(value) for key, value in values.items()},
                normalKineticEnergy=float(.5 * np.dot(row['m'], speedSquared)),
                peakNormalKineticEnergyDensity=float(.5 * np.max(row['rho'] * speedSquared)))


def _availableMax(series):
    return max((value for value in series if value is not None), default=None)


def _ratio(final, initial):
    return float(final / initial) if final is not None and initial is not None and initial > 0. else None


def _logSlope(times, amplitudes):
    """Median pairwise log slope, ignoring unresolved and zero amplitudes."""
    peak = _availableMax(amplitudes)
    # Projection below roundoff relative to a resolved peak has no useful log.
    floor = 0. if peak is None else np.finfo(float).eps * peak
    samples = [(t, np.log(a)) for t, a in zip(times, amplitudes, strict=True)
               if a is not None and a > floor]
    if len(samples) < 3:
        return None, len(samples)
    t, loga = np.array(samples).T
    i, j = np.triu_indices(len(samples), k=1)
    return float(np.median((loga[j] - loga[i]) / (t[j] - t[i]))), len(samples)


def _khSummary(profiles):
    times = [p['time'] for p in profiles]
    modes = {}
    for key in (*INTERFACES, 'combined'):
        series = [p['mode'][key] for p in profiles]
        amplitudes = [value['amplitude'] if value is not None else None for value in series]
        slope, samples = _logSlope(times, amplitudes)
        modes[key] = dict(initialAmplitude=amplitudes[0], finalAmplitude=amplitudes[-1],
                          peakAmplitude=_availableMax(amplitudes),
                          finalOverInitial=_ratio(amplitudes[-1], amplitudes[0]),
                          logSlope=slope, logSlopeSamples=samples)
    energies = {}
    for key in ('normalKineticEnergy', 'peakNormalKineticEnergyDensity'):
        initial, final = profiles[0][key], profiles[-1][key]
        energies[key] = dict(initial=initial, final=final, peak=max(p[key] for p in profiles),
                             finalOverInitial=_ratio(final, initial))
    return dict(mode=modes, **energies)


def _crossing(centers, density, level):
    """Interpolate a unique bracket in a profile oriented low to high density."""
    offsets = density - level
    # Treat a run of exact threshold samples as ambiguous; a single equality
    # belongs to one of its adjacent intervals.
    brackets = (offsets[:-1] < 0.) & (offsets[1:] >= 0.)
    downward = (offsets[:-1] >= 0.) & (offsets[1:] < 0.)
    indices = np.flatnonzero(brackets)
    if len(indices) != 1 or downward.any():
        return None
    i = indices[0]
    if offsets[i + 1] == 0.:
        if i + 2 >= len(offsets) or not offsets[i + 2] > 0.:
            return None
    fraction = -offsets[i] / (offsets[i + 1] - offsets[i])
    return i, float(centers[i] + fraction * (centers[i + 1] - centers[i]))


def _contactInterface(y, mass, area, center, edges):
    # Orient both interfaces from the low-density phase into the dense phase.
    direction = 1. if center < 0. else -1.
    distance = direction * _periodicDistance(y, center)
    massPerBin, _ = np.histogram(distance, edges, weights=mass)
    areaPerBin, _ = np.histogram(distance, edges, weights=area)
    density = np.full_like(areaPerBin, np.nan)
    np.divide(massPerBin, areaPerBin, out=density, where=areaPerBin > 0.)
    centers = .5 * (edges[:-1] + edges[1:])
    low, mid, high = (_crossing(centers, density, threshold) for threshold in (1.1, 1.5, 1.9))
    width = None
    if low is not None and high is not None:
        # Do not infer broadening across an empty bin.
        if low[1] < high[1] and np.isfinite(density[low[0]:high[0] + 2]).all():
            width = high[1] - low[1]
    return dict(location=None if mid is None else center + direction * mid[1], width=width,
                populatedBins=int(np.count_nonzero(areaPerBin)))


def _errorStats(error, area):
    return dict(mean=float(np.dot(area, error) / area.sum()),
                rms=float(np.sqrt(np.dot(area, error**2) / area.sum())),
                maxAbs=float(np.abs(error).max()))


def _contactProfile(row, edges):
    area = row['m'] / row['rho']
    pressure = row['p'] + .5 * sum(row[key]**2 for key in ('Bx', 'By', 'Bz'))
    acceleration = row.get('dvy')
    return dict(totalPressure=_errorStats(pressure - TOTAL_PRESSURE, area),
                normalVelocity=_errorStats(row['vy'], area),
                normalAcceleration=None if acceleration is None else _errorStats(acceleration, area),
                interface={name: _contactInterface(row['y'], row['m'], area, center, edges)
                           for name, center in INTERFACES.items()})


def _difference(value, baseline):
    return value - baseline if value is not None and baseline is not None else None


def _materialContact(profiles, y, mass):
    """Follow the nearest initial rows of the exterior and interior phases."""
    if profiles[0]['time'] != 0.:
        for point in profiles:
            point['materialInterface'] = dict.fromkeys(INTERFACES)
        return dict.fromkeys(INTERFACES)

    displacement = np.zeros_like(y)
    displacement[1:] = np.cumsum(_periodicDistance(np.diff(y, axis=0), 0.), axis=0)
    summary = {}
    for point in profiles:
        point['materialInterface'] = {}

    for name, center in INTERFACES.items():
        direction = 1. if center < 0. else -1.
        distance = direction * _periodicDistance(y[0], center)
        rows = {}
        for side, selection in (('outer', distance <= 0.), ('inner', distance > 0.)):
            if not selection.any():
                continue
            nearest = np.min(np.abs(distance[selection]))
            # Members of a planar lattice row share its initial y coordinate.
            # Tolerate roundoff in that coordinate, without a spatial bin.
            row = selection & np.isclose(np.abs(distance), nearest, rtol=0., atol=32. * np.finfo(y.dtype).eps)
            weights = mass[row] / mass[row].sum()
            dy = displacement[:, row]
            projected = distance[row] + direction * dy
            mean = projected @ weights
            rows[side] = dict(
                particles=int(row.sum()), meanDisplacement=dy @ weights,
                rmsDisplacement=np.sqrt(dy**2 @ weights),
                normalSpread=np.sqrt((projected - mean[:, None])**2 @ weights),
                mean=mean, minimum=projected.min(axis=1), maximum=projected.max(axis=1))
        separation = {}
        if len(rows) == 2:
            outer, inner = rows['outer'], rows['inner']
            mean = inner['mean'] - outer['mean']
            envelope = inner['minimum'] - outer['maximum']
            spread = np.hypot(inner['normalSpread'], outer['normalSpread']) / np.sqrt(2.)
            separation = dict(meanSeparation=mean, meanSeparationChange=mean - mean[0],
                              envelopeSeparation=envelope, envelopeSeparationChange=envelope - envelope[0],
                              rmsRowSpread=spread, rowBroadening=spread - spread[0])
        for i, point in enumerate(profiles):
            values = dict.fromkeys(('outer', 'inner', 'meanSeparation', 'meanSeparationChange',
                                    'envelopeSeparation', 'envelopeSeparationChange',
                                    'rmsRowSpread', 'rowBroadening'))
            for side, row in rows.items():
                values[side] = dict(particles=row['particles'], **{
                    key: float(row[key][i]) for key in ('meanDisplacement', 'rmsDisplacement', 'normalSpread')})
            values.update({key: float(value[i]) for key, value in separation.items()})
            point['materialInterface'][name] = values
        series = [p['materialInterface'][name] for p in profiles]
        envelopes = [p['envelopeSeparation'] for p in series if p['envelopeSeparation'] is not None]
        summary[name] = dict(
            initialMeanSeparation=series[0]['meanSeparation'], finalMeanSeparation=series[-1]['meanSeparation'],
            finalMeanSeparationChange=series[-1]['meanSeparationChange'],
            finalEnvelopeSeparation=series[-1]['envelopeSeparation'], minEnvelopeSeparation=min(envelopes, default=None),
            finalRowBroadening=series[-1]['rowBroadening'],
            peakRowBroadening=_availableMax(p['rowBroadening'] for p in series),
            peakRmsDisplacement={side: float(rows[side]['rmsDisplacement'].max()) if side in rows else None
                                 for side in ('outer', 'inner')})
    return summary


def _contactSummary(profiles):
    results = {}
    for key in ('totalPressure', 'normalVelocity', 'normalAcceleration'):
        series = [p[key] for p in profiles]
        available = [p for p in series if p is not None]
        results[key] = None if not available else dict(
            initialRms=series[0]['rms'] if series[0] is not None else None,
            finalRms=series[-1]['rms'] if series[-1] is not None else None,
            peakRms=max(p['rms'] for p in available),
            peakAbs=max(p['maxAbs'] for p in available))
    results['interface'] = {}
    for name in INTERFACES:
        series = [p['interface'][name] for p in profiles]
        baseline = series[0] if profiles[0]['time'] == 0. else dict(location=None, width=None)
        for point in series:
            point['displacement'] = _difference(point['location'], baseline['location'])
            point['broadening'] = _difference(point['width'], baseline['width'])
        results['interface'][name] = dict(
            initialWidth=baseline['width'], finalWidth=series[-1]['width'],
            finalDisplacement=series[-1]['displacement'], finalBroadening=series[-1]['broadening'],
            peakAbsDisplacement=_availableMax(abs(p['displacement']) if p['displacement'] is not None else None
                                              for p in series),
            peakBroadening=_availableMax(p['broadening'] for p in series),
            validSamples=dict(location=sum(p['location'] is not None for p in series),
                              width=sum(p['width'] is not None for p in series)))
    return results


def layerMetrics(dumps, deck):
    """Measure ordered public snapshots in the unit periodic layer box.

    The KH slope is a descriptive summary over available dumps, including
    the initial transient. A thin, localized seed has a smaller projected
    amplitude than its peak speed. The combined amplitude is phase coherent.
    The fixed exponential window may attenuate a displaced layer.

    Contact pressure, normal velocity and normal acceleration are errors
    against the exact stationary state, with area-weighted RMS norms.
    Contact locations and widths use the x-averaged SPH density on fixed
    normal bins. This thickness includes kernel and bin resolution, and is
    an apparent density width rather than a material mixing measurement.

    Material diagnostics follow the initial nearest rows on either side of
    each contact. They require fixed particle order and motion under half a
    box per output. Absolute displacements use global y. Separations are
    oriented toward the dense phase. A negative envelope separation indicates
    overlap in projected y, which may occur at different x. The RMS spread
    about the two individual row means measures row distortion independently
    of bulk translation or changes to the distance between row means. It
    measures material geometry even when the density profile lacks crossings.
    Changes are computed from t=0. Missing measurements use None. Extrema
    refer to sampled dumps.
    """
    times = np.asarray(dumps['time'])
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.):
        raise ValueError('Layer metrics require nonempty, increasing snapshot times')

    fields = ('y', 'm', 'rho', 'vy')
    if deck.contact:
        fields += ('p', 'Bx', 'By', 'Bz')
        if 'dvy' in dumps:
            fields += ('dvy',)
        halfBins = max(1, round(.25 / deck.psep))
        edges = np.linspace(-.25, .25, 2 * halfBins + 1)
        measure = lambda row: _contactProfile(row, edges)
    elif deck.layer:
        fields += ('x',)
        measure = _khProfile
    else:
        raise ValueError('Layer metrics require a contact or shear-layer deck')

    profiles = [dict(time=float(t), **measure({key: dumps[key][i] for key in fields}))
                for i, t in enumerate(times)]
    if deck.contact:
        summary = _contactSummary(profiles)
        summary['materialInterface'] = _materialContact(profiles, dumps['y'], dumps['m'][0])
        return dict(totalPressureTarget=TOTAL_PRESSURE, binSpacing=float(edges[1] - edges[0]),
                    profiles=profiles, summary=summary)
    return dict(modeNumber=MODE, wavenumber=WAVENUMBER, Bx=float(deck.layerBx),
                profiles=profiles, summary=_khSummary(profiles))
