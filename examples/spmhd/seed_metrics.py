"""Linear and energy diagnostics for the periodic longitudinal cleaning wave."""
import numpy as np

from warpSPH.sample.spmhd_phantom import SEED_AMPLITUDE, XMIN, XMAX


# Seed deck units: rho=1, gamma*p=1, mu=1 and a single period in x.
_K = 2.*np.pi/(XMAX[0]-XMIN[0])
_GAMMA = 5./3.
_DIVERGENCE_FIELDS = ('cleaningDivergence', 'symmetricDivergence', 'divB')


def seedSolution(t, sigma, h):
    """Return the signed Bx sine and phi cosine amplitudes.

    Linearize the equations for phi=psi/c_h (Tricco, Price & Bate 2016)
    about fluid at rest in x, with constant c_h=1 and h. The amplitudes
    obey b'=k*f, f'=-k*b-(sigma/h)*f with (b,f)(0)=(1e-4,0).
    """
    t = np.asarray(t, dtype=float)
    if sigma is None:
        return np.full_like(t, SEED_AMPLITUDE), np.zeros_like(t)
    if not np.isfinite(sigma) or sigma < 0. or not np.isfinite(h) or h <= 0.:
        raise ValueError('Expected nonnegative cleaning sigma and positive h')
    halfDamping = sigma/(2.*h)
    if halfDamping < _K:
        frequency = np.sqrt((_K-halfDamping)*(_K+halfDamping))
        decay = np.exp(-halfDamping*t)
        sine = decay*t*np.sinc(frequency*t/np.pi)
        magnetic = decay*np.cos(frequency*t) + halfDamping*sine
    elif halfDamping > _K:
        root = np.sqrt((halfDamping-_K)*(halfDamping+_K))
        slowDecay = np.exp(-(_K**2/(halfDamping+root))*t)
        sine = slowDecay*(-np.expm1(-2.*root*t))/(2.*root)
        magnetic = slowDecay + (_K**2/(halfDamping+root))*sine
    else:
        decay = np.exp(-halfDamping*t)
        sine = decay*t
        magnetic = decay + halfDamping*sine
    return SEED_AMPLITUDE*magnetic, -SEED_AMPLITUDE*_K*sine


def _timeRMS(values, time):
    return float(np.sqrt(np.trapezoid(values**2, time)/(time[-1]-time[0])))


def _samples(values):
    return dict(initial=float(values[0]), final=float(values[-1]), peakAbsolute=float(np.max(abs(values))))


def _integrate(power, time):
    return np.concatenate(([0.], np.cumsum(.5*(power[1:]+power[:-1])*np.diff(time))))


def seedMetrics(trace, sigma):
    """Score accepted-state amplitudes and budgets from a normalized wave trace."""
    time = np.asarray(trace['time'])
    if len(time) < 2 or time[0] != 0. or not np.all(np.diff(time) > 0.):
        raise ValueError('Expected an accepted time sequence starting at zero')
    m, rho, h = (trace[key] for key in ('m', 'rho', 'h'))
    if not np.all(rho > 0.) or not np.all(h > 0.):
        raise ValueError('Seed metrics require positive rho and h')
    initialVolume = m[0]/rho[0]
    initialH = float(np.average(h[0], weights=initialVolume))
    expectedB, expectedPhi = seedSolution(time, sigma, initialH)
    expectedModes = np.stack((expectedB, expectedPhi), axis=1)/SEED_AMPLITUDE

    divergenceFields = tuple(key for key in _DIVERGENCE_FIELDS if key in trace)
    rows = len(time)
    modes = np.empty((rows, 3, 2))
    modeResidual = np.empty((rows, 2))
    divergence = {key: np.empty((rows, 3)) for key in divergenceFields}
    magnetic, scalar, dampedPower, transferPower, hydroChange = np.zeros((5, rows))
    propagation = {}
    for i, x in enumerate(trace['x']):
        volume = m[i]/rho[i]
        weights = volume/volume.sum()
        sinX, cosX = np.sin(_K*(x-XMIN[0])), np.cos(_K*(x-XMIN[0]))
        basis = np.stack((np.ones_like(x), sinX, cosX), axis=1)
        weightedBasis = basis.T*weights
        fields = np.stack((trace['Bx'][i], trace['phi'][i]), axis=1)
        modes[i] = np.linalg.solve(weightedBasis@basis, weightedBasis@fields)
        residual = fields - basis@modes[i]
        modeResidual[i] = np.sqrt(weights@(residual**2))
        continuumDivB = _K*(modes[i, 1, 0]*cosX-modes[i, 2, 0]*sinX)
        for key in divergenceFields:
            observed = trace[key][i]
            divergence[key][i] = (
                np.sqrt(weights@(observed**2)),
                np.sqrt(weights@((observed-continuumDivB)**2)),
                np.sqrt(weights@((observed-_K*expectedB[i]*cosX)**2)),
            )

        b2 = sum(trace[key][i]**2 for key in ('Bx', 'By', 'Bz'))
        magnetic[i] = .5*(volume@b2)
        scalarDensity = volume*fields[:, 1]**2
        scalar[i] = .5*scalarDensity.sum()
        if sigma is not None:
            cleanSpeed = np.sqrt((_GAMMA*trace['p'][i]+b2)/rho[i])
            dampedPower[i] = sigma*(scalarDensity@(cleanSpeed/h[i]))
            if 'cleaningDivergence' in trace:
                drive = cleanSpeed*trace['cleaningDivergence'][i]
                transferPower[i] = -(volume*fields[:, 1])@drive
                if i == 0 and sigma == 0. and magnetic[i] > 0.:
                    # Freeze the initial operator A = c_h D and volume weights.
                    # Conjugacy gives B'' = -A* A B for cleaning alone. The
                    # Rayleigh frequency is a mode estimate, exact only for
                    # an eigenmode of this frozen operator. Uniform z drift
                    # preserves the linear lattice symbol; particle deformation,
                    # other MHD terms and time discretization are excluded.
                    driveNorm2 = volume@(drive**2)
                    propagation['initialOperatorPhaseSpeed'] = float(np.sqrt(driveNorm2/(2.*magnetic[i]))/_K)
                    if driveNorm2 > 0.:
                        projected = cosX*((volume*cosX)@drive)/((volume*cosX)@cosX)
                        propagation['initialOperatorCosineResidual'] = float(
                            np.sqrt((volume@((drive-projected)**2))/driveNorm2))
        # Subtract internal and kinetic energies before the reduction to
        # resolve changes on the seed scale despite the large thermal baseline.
        specificChange = trace['u'][i]-trace['u'][0]
        for key in ('vx', 'vy', 'vz'):
            v, v0 = trace[key][i], trace[key][0]
            specificChange += .5*(v-v0)*(v+v0)
        hydroChange[i] = m[i]@specificChange

    seedEnergy = magnetic[0]
    if seedEnergy <= 0.:
        raise ValueError('Missing initial magnetic seed energy')
    loss = _integrate(dampedPower, time)/seedEnergy
    magnetic /= seedEnergy
    scalar /= seedEnergy
    hydroChange /= seedEnergy
    transfer = scalar-scalar[0]+loss
    closure = magnetic-magnetic[0]+transfer+hydroChange
    expectedLoss = np.zeros(rows) if not sigma else 1.-(expectedModes**2).sum(axis=1)
    energy = dict(
        magnetic=_samples(magnetic), cleaning=_samples(scalar), damped=_samples(loss),
        netTransferIntoCleaning=_samples(transfer), hydroChange=_samples(hydroChange),
        accountedChange=_samples(closure),
        analyticMagnetic=_samples(expectedModes[:, 0]**2),
        analyticCleaning=_samples(expectedModes[:, 1]**2),
        analyticDamped=_samples(expectedLoss), timeRMSDampedError=_timeRMS(loss-expectedLoss, time),
    )
    if 'cleaningDivergence' in trace:
        # The retained force operator may have been evaluated at a predictor
        # stage. The accepted phi and predictor divergence give a mixed-stage
        # quadrature estimate, separate from the accepted-state energy balance.
        mixedStageTransfer = _integrate(transferPower, time)/seedEnergy
        energy.update(mixedStageTransferIntoCleaning=_samples(mixedStageTransfer),
                      mixedStageTransferResidual=_samples(mixedStageTransfer-transfer))

    inPhase = np.stack((modes[:, 1, 0], modes[:, 2, 1]), axis=1)/SEED_AMPLITUDE
    quadrature = np.stack((modes[:, 2, 0], modes[:, 1, 1]), axis=1)/SEED_AMPLITUDE
    modeError = inPhase-expectedModes
    if sigma == 0. and np.max(np.diff(time))*_K < np.pi and np.all(np.linalg.norm(inPhase, axis=1) > 1.e-6):
        # With no damping Bx ± phi are signals moving in opposite directions.
        # The rotating coefficient pair carries their phase even at Bx's nodes.
        phase = np.unwrap(np.arctan2(-inPhase[:, 1], inPhase[:, 0]))
        phase -= phase[0]
        phaseSpeed = float(phase[-1]/(_K*time[-1]))
        propagation.update(phaseSpeed=phaseSpeed, peakAbsolutePhaseError=float(np.max(abs(phase-_K*time))))
        if 'initialOperatorPhaseSpeed' in propagation:
            propagation['phaseSpeedMinusInitialOperator'] = phaseSpeed-propagation['initialOperatorPhaseSpeed']

    divScale = _K*SEED_AMPLITUDE/np.sqrt(2.)
    divergenceScores = {
        key: dict(rmsOverInitialAnalyticRMS=_samples(values[:, 0]/divScale),
                  startupRMSDifferenceOverInitialAnalyticRMS=float(values[0, 1]/divScale),
                  timeRMSDifferenceFromAcceptedModeDerivative=_timeRMS(values[:, 1]/divScale, time),
                  timeRMSDifferenceFromLinearSolution=_timeRMS(values[:, 2]/divScale, time))
        for key, values in divergence.items()
    }
    modeScores = {}
    for index, name in enumerate(('Bx', 'phi')):
        modeScores[name] = dict(
            signedCoefficientOverSeed=_samples(inPhase[:, index]),
            analyticSignedCoefficientOverSeed=_samples(expectedModes[:, index]),
            timeRMSErrorOverSeed=_timeRMS(np.hypot(modeError[:, index], quadrature[:, index]), time),
            peakAbsoluteOrthogonalCoefficientOverSeed=float(np.max(abs(quadrature[:, index]))),
            peakSpatialResidualRMSOverSeed=float(modeResidual[:, index].max()/SEED_AMPLITUDE),
        )

    return dict(
        linearModel=dict(h=initialH, cleaningSpeed=1., sigma=sigma, wavenumber=_K),
        mode=modeScores, propagation=propagation, divergence=divergenceScores,
        timestep=dict(steps=rows-1, maxAcceptedDt=float(np.max(np.diff(time)))),
        seedEnergy=float(seedEnergy),
        energyOverSeed=energy,
        history=dict(time=time.tolist(), signedBxOverSeed=inPhase[:, 0].tolist(),
                     signedPhiOverSeed=inPhase[:, 1].tolist(), netTransferOverSeed=transfer.tolist(),
                     dampedOverSeed=loss.tolist(), accountedChangeOverSeed=closure.tolist()),
    )
