"""Physical diagnostics for Phantom's oblique circularly polarized Alfvén wave."""
import numpy as np

from phantom_reference import _norm, _positions
from warpSPH.sample.spmhd_phantom import (
    ALFVEN_AMPLITUDE, ALFVEN_BASIS, ALFVEN_ORIGIN, ALFVEN_PRESSURE, WAVE_NUMBER, phantomWaveResolution,
)


_BASIS = np.asarray(ALFVEN_BASIS)

# get-errors.sh reads the first-period dump with splash.defaults,
# which selects rotated B2 and sets INORMALISEERRORS=F.
_ARCHIVE_NORMS = {
    'alfven16': (7.22630e-2, 8.02566e-2, 1.13827e-1),
    'alfven22': (4.83283e-2, 5.36754e-2, 7.59108e-2),
    'alfven32': (2.36864e-2, 2.63032e-2, 3.72118e-2),
}


def archivedAlfvenNorms(case):
    """Return the matching archived row with its resolution and normalization."""
    if case not in _ARCHIVE_NORMS:
        raise ValueError(f'No oblique archive norm specified for {case}')
    l1, l2, linf = _ARCHIVE_NORMS[case]
    return dict(case=case, nx=phantomWaveResolution(case), dumpIndex=1, normalized=False,
                source='phantom-examples at 586e55d, mhd/alfven/errors.txt',
                savedSettings='mhd/alfven/get-errors.sh and splash.defaults', L1=l1, L2=l2, Linf=linf)


def _vectors(snapshot, vector, components):
    if vector in snapshot:
        return snapshot[vector]
    if all(key in snapshot for key in components):
        return np.stack([snapshot[key] for key in components], axis=-1)
    return None


def waveCoordinates(snapshot):
    """Return x · e1 and the transverse B2 and B3 in the wave's basis."""
    x1 = _positions(snapshot) @ _BASIS[0]
    field = _vectors(snapshot, 'B', ('Bx', 'By', 'Bz'))
    if field is None:
        return x1, None, None
    transverse = field @ _BASIS[1:].T
    return x1, transverse[..., 0], transverse[..., 1]


def wavePhase(x1, time):
    """The equal-sign transverse v and B launch the wave toward -e1."""
    return WAVE_NUMBER*(x1-ALFVEN_ORIGIN+time)


def _fundamental(transverse2, transverse3, phase):
    return (transverse3+1j*transverse2)*np.exp(-1j*phase)


def _polarization(transverse2, transverse3, phase):
    mode = _fundamental(transverse2, transverse3, phase)
    coefficient = mode.mean()
    return dict(amplitude=float(abs(coefficient)), phaseErrorRadians=float(np.angle(coefficient)),
                scatter=float(np.sqrt(np.mean(abs(mode-coefficient)**2))),
                relativeRMS=float(np.sqrt(np.mean(abs(mode/ALFVEN_AMPLITUDE-1.)**2))))


def scoreAlfvenWave(snapshot):
    """Measure primitive accuracy and polarization at the accepted snapshot time."""
    time = float(snapshot['time'])
    gamma = snapshot.get('gamma', 5./3.)
    x1, b2, b3 = waveCoordinates(snapshot)
    phase = wavePhase(x1, time)
    transverse2 = ALFVEN_AMPLITUDE*np.sin(phase)
    transverse3 = ALFVEN_AMPLITUDE*np.cos(phase)
    rho = snapshot['rho']
    result = dict(time=time, analytic={'rho': _norm(rho-1.)}, positivity={'rho': float(rho.min())})
    if 'u' in snapshot:
        u = snapshot['u']
        pressure = (gamma-1.)*rho*u
        result['analytic'].update(u=_norm(u-ALFVEN_PRESSURE/(gamma-1.)), p=_norm(pressure-ALFVEN_PRESSURE))
        result['positivity'].update(u=float(u.min()), p=float(pressure.min()))
    velocity = _vectors(snapshot, 'v', ('vx', 'vy', 'vz'))
    if velocity is not None:
        v1, v2, v3 = (velocity @ _BASIS.T).T
        result['analytic'].update(v1=_norm(v1), v2=_norm(v2-transverse2), v3=_norm(v3-transverse3))
        result['velocity'] = _polarization(v2, v3, phase)
        if 'mass' in snapshot:
            result['transverseKineticEnergy'] = float(np.sum(.5*snapshot['mass']*(v2**2+v3**2)))
    if b2 is not None:
        field = _vectors(snapshot, 'B', ('Bx', 'By', 'Bz'))
        b1 = field @ _BASIS[0]
        result['analytic'].update(B1=_norm(b1-1.), B2=_norm(b2-transverse2), B3=_norm(b3-transverse3))
        result['field'] = _polarization(b2, b3, phase)
        if 'mass' in snapshot and np.all(rho > 0.):
            result['transverseMagneticEnergy'] = float(np.sum(.5*snapshot['mass']*(b2**2+b3**2)/rho))
        if 'divB' in snapshot:
            magnitude = np.linalg.norm(field, axis=1)
            div = np.divide(snapshot['h']*abs(snapshot['divB']), magnitude,
                            out=np.zeros_like(magnitude), where=magnitude>0.)
            result['maxScaledDivB'] = float(div.max())
    return result


def waveDirection(trace):
    """Measure phase speed during the first crossing using all saved rows."""
    times = trace['time']
    if (len(times) < 2 or times[0] != 0. or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0.)):
        return dict(phaseSpeedAlongE1=None, quarterPeriod=None, unavailableReason='Invalid accepted time sequence')
    length = int(np.searchsorted(times, 1.+1.e-12, side='right'))
    interior = np.flatnonzero((times[:length] > 0.) & (times[:length] < 1.-1.e-12))
    if len(interior) == 0 or times[-1] < 1.-1.e-12:
        return dict(phaseSpeedAlongE1=None, quarterPeriod=None, unavailableReason='Missing first-period samples')
    if np.any(np.diff(times[:length]) >= .5):
        return dict(phaseSpeedAlongE1=None, quarterPeriod=None, unavailableReason='First-period phase is undersampled')
    # Spatial demodulation only. A left-moving wave gains +k t phase.
    coefficients = np.empty(length, dtype=np.complex128)
    for step in range(length):
        row = {key: trace[key][step] for key in ('x', 'y', 'z', 'Bx', 'By', 'Bz')}
        x1, b2, b3 = waveCoordinates(row)
        coefficients[step] = _fundamental(b2, b3, wavePhase(x1, 0.)).mean()
    phase = np.unwrap(np.angle(coefficients))
    speed = -np.polyfit(times[:length], phase, 1)[0]/WAVE_NUMBER
    quarter = int(interior[np.argmin(abs(times[interior]-.25))])
    relativePhase = phase[quarter]-phase[0]
    elapsed = float(times[quarter]-times[0])
    return dict(phaseSpeedAlongE1=float(speed), direction= 'negative e1' if speed < 0. else 'positive e1',
                quarterPeriod=dict(step=quarter, time=float(times[quarter]), phaseAdvanceRadians=float(relativePhase),
                                   leftMovingResidualRadians=float(np.angle(np.exp(1j*(relativePhase-WAVE_NUMBER*elapsed)))),
                                   rightMovingResidualRadians=float(np.angle(np.exp(1j*(relativePhase+WAVE_NUMBER*elapsed))))))
