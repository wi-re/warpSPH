"""Offline diagnostics for the periodic double current sheet on [0, 2]²."""

import numpy as np

from nd21_2d_scores import coarseMap


BOX = 2.
FIELD = ('Bx', 'By', 'Bz')
VELOCITY = ('vx', 'vy', 'vz')
FACE = ('BxFace', 'ByFace')
PRIMITIVES = ('rho', 'p', 'u', *VELOCITY, *FIELD)


def sheetDivergence(trace, local, fieldSquared):
    """Compare h |div B| / |B| to the same numerator in upstream field units."""
    step, particle = np.unravel_index(local.argmax(), local.shape)
    upstream = trace['h'] * np.abs(trace['divB'])  # |B_upstream| = 1
    return dict(localPeak=float(local[step, particle]), time=float(trace['time'][step]),
                field=float(np.sqrt(fieldSquared[step, particle])),
                upstreamAtLocalPeak=float(upstream[step, particle]), upstreamPeak=float(upstream.max()),
                upstreamFinalMean=float(upstream[-1].mean()))


def unitSquare(row):
    """Adapt positions to the existing unit-square CIC conventions."""
    return dict(row, x=row['x']/BOX-.5, y=row['y']/BOX-.5)


def _transportedField(x, y, t):
    """Ideal magnetic push-forward under the prescribed initial velocity."""
    x0 = (x - .1*t*np.sin(np.pi*y)) % BOX
    by = np.where((x0 >= .5) & (x0 <= 1.5), -1., 1.)
    return .1*np.pi*t*np.cos(np.pi*y)*by, by


def _energy(row, volume, mass):
    return dict(thermal=float(np.sum(mass*row['u'])),
                magnetic=float(.5*np.sum(volume*sum(row[key]**2 for key in FIELD))),
                kinetic=float(.5*np.sum(mass*sum(row[key]**2 for key in VELOCITY))))


def _signedFlux(by, area):
    """Mean over y of horizontally integrated positive and negative B_y."""
    pos = float(np.sum(area*np.maximum(by, 0.))/BOX)
    neg = float(np.sum(area*np.maximum(-by, 0.))/BOX)
    return dict(positive=pos, negativeMagnitude=neg, signed=pos-neg, unsigned=pos+neg)


def _againstSign(by, referenceSign, area):
    return float(np.sum(area*np.maximum(-by*referenceSign, 0.))/BOX)


def _potential(bx, by, *, face):
    """Least-squares zero-mean A_z with B=(∂y A_z, -∂x A_z)."""
    n = len(bx)
    theta = 2.*np.pi*np.fft.fftfreq(n)
    # CT stores the lower faces, so its corner-to-face differences use
    # forward differences. The common cell map instead uses Fourier derivatives.
    symbol = np.expm1(1j*theta) if face else 1j*theta
    dx, dy = symbol[None, :]*(n/BOX), symbol[:, None]*(n/BOX)
    bxhat, byhat = np.fft.fft2(bx), np.fft.fft2(by)
    denom = np.abs(dx)**2 + np.abs(dy)**2
    active = denom > 0.
    if not face and n % 2 == 0:
        # Cell-centred Nyquist modes have no resolved real spectral derivative.
        active[n//2, :] = active[:, n//2] = False
    ahat = np.divide(dy.conj()*bxhat-dx.conj()*byhat, denom, out=np.zeros_like(bxhat), where=active)
    rb = bx-bx.mean()-np.fft.ifft2(dy*ahat).real
    rc = by-by.mean()+np.fft.ifft2(dx*ahat).real
    residual = float(np.sqrt(np.mean(rb**2+rc**2)))
    return np.fft.ifft2(ahat).real, residual


def _sheetExtrema(potential, *, face):
    n = len(potential)
    x = (np.arange(n) + (0. if face else .5))*BOX/n
    details = {}
    for name, half, sign in (('left', x < 1., 1.), ('right', x >= 1., -1.)):
        samples = potential[:, half]
        indices = np.argmin(sign*samples, axis=1)
        interior = (indices > 0) & (indices < samples.shape[1]-1)
        valid = int(interior.sum())
        ridge = samples[np.arange(n), indices]
        details[name] = dict(
            validRows=valid, rows=n,
            potentialRange=float(np.ptp(ridge)) if valid == n else None,
            locationRange=float(np.ptp(x[half][indices])) if valid == n else None)
    return details


def _fluxFunction(bx, by, *, face):
    az, residual = _potential(bx, by, face=face)
    return dict(projectionRmsResidual=residual, meanField=[float(bx.mean()), float(by.mean())],
                sheets=_sheetExtrema(az, face=face))


def _commonProjection(row, expectedBx, expectedBy, nx):
    try:
        actual = coarseMap(unitSquare(row), nx)
        advected = coarseMap(unitSquare(dict(row, Bx=expectedBx, By=expectedBy)), nx)
    except ValueError as error:
        if str(error) != 'Empty coarse comparison cell':
            raise
        return dict(measured=None, advected=None, reason='Empty CIC cell')
    return dict(measured=_fluxFunction(actual['Bx'], actual['By'], face=False),
                advected=_fluxFunction(advected['Bx'], advected['By'], face=False),
                reason=None)


def _measure(rows, times, gamma, analysisNx, *, gridCellArea=None, initialSign=None):
    profiles = []
    for row, time in zip(rows, times, strict=True):
        if gridCellArea is None:
            mass = row['m']
            area = mass/row['rho']
        else:
            area = np.full_like(row['rho'], gridCellArea)
            mass = area*row['rho']

        energy = _energy(row, area, mass)
        baseline = profiles[0]['energy'] if profiles else energy
        loss = baseline['magnetic']-energy['magnetic']
        heat = energy['thermal']-baseline['thermal']
        work = energy['kinetic']-baseline['kinetic']
        energy.update(total=float(energy['magnetic']+energy['thermal']+energy['kinetic']),
                      magneticLoss=loss, thermalGain=heat, kineticGain=work,
                      transferResidual=heat+work-loss,
                      relativeTotalChange=(heat+work-loss)/(baseline['magnetic']+baseline['thermal']+baseline['kinetic']))
        entropy = float(np.sum(mass*(np.log(row['p'])-gamma*np.log(row['rho']))))
        divergence = None
        if 'divB' in row:
            divergence = dict(rms=float(np.sqrt(np.average(row['divB']**2, weights=area))),
                              maxAbs=float(np.abs(row['divB']).max()))

        bx, by = _transportedField(row['x'], row['y'], time)
        flux = _signedFlux(row['By'], area)
        reference = _signedFlux(by, area)
        flux.update(
            advected=reference,
            positiveChangeFromInitial=flux['positive']-(profiles[0]['flux']['positive'] if profiles else flux['positive']),
            negativeMagnitudeChangeFromInitial=(flux['negativeMagnitude'] -
                (profiles[0]['flux']['negativeMagnitude'] if profiles else flux['negativeMagnitude'])),
            oppositeAdvectedSign=_againstSign(row['By'], by, area),
            oppositeInitialMaterialSign=None if initialSign is None else _againstSign(row['By'], initialSign, area))
        projection = _commonProjection(row, bx, by, analysisNx)
        if gridCellArea is not None:
            flux['nativeYFace'] = _signedFlux(row['ByFace'], area)
            projection['nativeCT'] = _fluxFunction(row['BxFace'], row['ByFace'], face=True)

        profiles.append(dict(time=float(time), flux=flux, energy=energy, fluxFunction=projection,
                             entropyChange=entropy-(profiles[0]['entropy'] if profiles else entropy),
                             entropy=entropy, divergence=divergence, minRho=float(row['rho'].min()),
                             minU=float(row['u'].min()), minP=float(row['p'].min())))
    maxDiv = max((p['divergence']['maxAbs'] for p in profiles if p['divergence'] is not None), default=None)
    return dict(analysisNx=analysisNx, profiles=profiles,
                summary=dict(initial=profiles[0], final=profiles[-1],
                             peakAbsoluteEnergyChange=max(abs(p['energy']['relativeTotalChange']) for p in profiles),
                             peakAbsoluteDivergence=maxDiv,
                             minRho=min(p['minRho'] for p in profiles), minU=min(p['minU'] for p in profiles),
                             minP=min(p['minP'] for p in profiles)))


def _checkTimes(times, analysisNx):
    if times.ndim != 1 or not times.size or times[0] != 0. or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.):
        raise ValueError('Sheet metrics require ordered finite snapshots starting at zero')
    if not isinstance(analysisNx, (int, np.integer)) or analysisNx < 8 or analysisNx % 4:
        raise ValueError('Analysis resolution must be a multiple of four and at least eight')


def sheetMetrics(dumps, deck, *, analysisNx=32):
    """Measure particle snapshots on the fixed-period double-sheet domain.

    Positive and negative B_y integrals can change under ideal bending,
    projection, or quadrature, and do not measure connectivity or reconnection
    rate. The comparison transports the initial field using the imposed
    velocity as a prescribed incompressible map. The coupled MHD velocity
    evolves, so the map is a kinematic control. The particle-tag diagnostic
    follows the original particle order and records opposing B_y polarity,
    which can also occur by ideal rotation.

    Variation of the reconstructed A_z ridge along y is an island proxy. A
    corrugated ideal sheet has constant extremal A_z along its ridge in the
    continuum. Sampling, smoothing, divergence and misidentified ridges can
    produce variation. The same reconstruction of the prescribed transport
    shows its sampling floor. Missing CIC cells or unresolved ridge locations
    retain null diagnostics. Nothing here identifies X or O points.
    """
    times = np.asarray(dumps['time'])
    _checkTimes(times, analysisNx)
    keys = ('x', 'y', 'm', *PRIMITIVES)
    if 'divB' in dumps:
        keys += ('divB',)
    rows = ({key: dumps[key][i] for key in keys} for i in range(len(times)))
    return _measure(rows, times, deck.gamma, analysisNx, initialSign=np.sign(dumps['By'][0]))


def sheetGridMetrics(data, deck, *, analysisNx=32):
    """Measure native CT snapshots and reconstruct A_z at their grid corners."""
    times = np.asarray(data['time'])
    _checkTimes(times, analysisNx)
    nx = int(data['nx'])
    keys = (*PRIMITIVES, *FACE, 'divB')
    # Load each compressed field once rather than decompressing per snapshot.
    values = {key: data[key] for key in keys}
    x, y = data['x'], data['y']
    rows = (dict(x=x, y=y, **{key: array[i] for key, array in values.items()}) for i in range(len(times)))
    return _measure(rows, times, deck.gamma, analysisNx, gridCellArea=(BOX/nx)**2)
