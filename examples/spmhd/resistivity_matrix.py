"""Compare the v2.1 artificial resistivity options at fixed per-case settings."""
import numpy as np

from nd21_2d_reference import CASES as PLANE, CLOCKS
from nd21_matrix import matrixParser, runMatrix
from nd21_reference import SHOCK_RESISTIVITY
from resistivity_metrics import initialSource, resistivityMetrics
from validate_nd21 import compare as compareShock, load
from validate_nd21_2d import compare as comparePlane


CASES_TO_RUN = (*[name for name, deck in PLANE.items() if deck.alphaBMin is not None], *SHOCK_RESISTIVITY)


def clockDiagnostics(reference, candidate, config):
    """Keep raw and used limits separate. No last-step proposal is consumed."""
    a, b = candidate, reference
    def limits(data):
        force = config.forceFactor*data['dtForce'][1:-1]
        acoustic = config.courantFactor*data['dtCourant'][1:-1]
        return dict(minForceToCourant=float(np.min(force/acoustic)),
                    forceBelowCourant=int(np.sum(force < acoustic)))
    result = dict(warpSPH=limits(a), ndspmhd=limits(b))
    if len(a['time']) == len(b['time']):
        result.update(time=float(np.abs(a['time']-b['time']).max()),
                      usedDt=float(np.abs(a['dt'][:-1]-b['dt'][:-1]).max()))
    return result


def score(case, reference, candidate, args):
    planar = case in PLANE
    report = (comparePlane if planar else compareShock)(reference, candidate)
    base, variant = case.split('-ar-')
    mode, _, sensitivity = variant.partition('-')
    report['resistivity'] = dict(mode=mode, sensitivity=sensitivity or None)
    public = load(reference/'release/dumps.npz')
    report['resistivity']['ndspmhd'] = resistivityMetrics(base, public)
    report['resistivity']['warpSPH'] = resistivityMetrics(base, load(candidate/'dumps.npz'))
    with np.load(reference/'diagnostic/trace.npz') as b, np.load(candidate/'trace.npz') as a:
        from decks import configuration
        config = configuration(case)
        report['clockDiagnostics'] = clockDiagnostics(
            {k: b[k] for k in CLOCKS}, {k: a[k] for k in CLOCKS}, config)
        for name, trace in (('warpSPH', a), ('ndspmhd', b)):
            coefficient = trace['alphaB']
            report['resistivity'][name]['coefficientRange'] = [float(coefficient.min()), float(coefficient.max())]
            if config.iavlimB:
                report['resistivity'][name]['initialSource'] = initialSource(public, trace, config.iavlimB)
            elif np.any(coefficient != config.alphaBMin) or np.any(trace['dalphaB']):
                raise ValueError('Fixed resistivity changed in the accepted history')
    return report


if __name__ == '__main__':
    runMatrix(matrixParser(__doc__, CASES_TO_RUN).parse_args(), score)
