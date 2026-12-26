"""Match explicit NDSPMHD diffusion to a periodic force-free magnetic mode."""
import numpy as np

from nd21_2d_reference import CASES
from nd21_matrix import matrixParser, runMatrix
from ohmic_metrics import ohmicClock, ohmicMetrics
from validate_nd21 import load
from validate_nd21_2d import compare


OHMIC = tuple(key for key, deck in CASES.items() if deck.ohmicEta is not None)


def score(case, reference, candidate, args):
    deck = CASES[case]
    report = compare(reference, candidate)
    if deck.ohmicEta is None or case != report['case']:
        raise ValueError('Expected a matching force-free Ohmic case')
    for name, snapshots, history in [('warpSPH', candidate, candidate),
                                     ('ndspmhd', reference/'release', reference/'diagnostic')]:
        report[name]['ohmic'] = ohmicMetrics(load(snapshots/'dumps.npz'), deck)
        with np.load(history/'trace.npz') as trace:
            report[name]['ohmicClock'] = ohmicClock(trace, deck)
    return report


if __name__ == '__main__':
    runMatrix(matrixParser(__doc__, OHMIC).parse_args(), score)
