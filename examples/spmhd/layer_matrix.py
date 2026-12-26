"""Score magnetic contacts and double shear against NDSPMHD and optional CT grids."""
from pathlib import Path

import numpy as np

from layer_metrics import layerMetrics
from nd21_2d_athena import checkLayerInitial
from nd21_2d_reference import CASES
from nd21_2d_scores import FIELDS, gridError, snapshot
from nd21_matrix import matrixParser, runMatrix
from validate_nd21 import load
from validate_nd21_2d import compare


LAYERS = tuple(k for k, d in CASES.items() if d.layer)


def gridCase(deck):
    if not deck.layer or deck.contact or deck.unseeded:
        raise ValueError('Only the shear controls use an external grid')
    return {.05: 'kh64-weak', .5: 'kh64', 1.: 'kh64-strong'}[deck.layerBx]


def gridComparison(data, deck, dumps):
    """Use exact endpoint maps and matched-time modes. Keep interpolation brackets."""
    nx = int(data['nx'])
    if (data['case'] != deck.name or data['divergenceOperator'] != 'faceCenteredCT'
            or data['gamma'] != deck.gamma or data['mu'] != 1. or data['x'].shape != (nx, nx)
            or data['time'][0] != 0. or data['time'][-1] != deck.end
            or not np.array_equal(data['targetTime'], deck.times)):
        raise ValueError('Incompatible Kelvin–Helmholtz grid, units or clock')
    x, y = data['x'], data['y']
    initial = {k: data[k][0] for k in (*FIELDS, 'Bz', 'vz', 'BxFace', 'ByFace', 'BzFace')}
    checkLayerInitial(dict(initial, x=x, y=y), deck)
    end = {k: data[k][-1] for k in FIELDS}
    rho = data['target_rho'].reshape(len(deck.times), -1)
    samples = dict(time=deck.times, rho=rho, m=rho/nx**2,
                   x=np.broadcast_to(x.ravel(), rho.shape), y=np.broadcast_to(y.ravel(), rho.shape),
                   vy=data['target_vy'].reshape(rho.shape))
    return dict(nx=nx, modeHistory=layerMetrics(samples, deck),
                brackets=data['targetBracketTime'].tolist(), weights=data['targetUpperWeight'].tolist(),
                endpointErrors=gridError(snapshot(dumps, -1), dict(end, x=x, y=y)))


def score(case, reference, candidate, args):
    deck = CASES[case]
    report = compare(reference, candidate)
    public = load(reference/'release/dumps.npz')
    outputs = load(candidate/'dumps.npz')
    for label, data in [('warpSPH', outputs), ('ndspmhd', public)]:
        report[label]['layers'] = layerMetrics(data, deck)
        report[label]['mass'] = float(data['m'][0].sum())
    if args.athena and not deck.contact and not deck.unseeded:
        grids = {}
        for folder in args.athena:
            with np.load(folder/gridCase(deck)/'reference.npz') as data:
                result = gridComparison(data, deck, outputs)
                if result['nx'] in grids:
                    raise ValueError('Duplicate grid resolution')
                grids[result['nx']] = result
        report['athena'] = grids
    return report


if __name__ == '__main__':
    parser = matrixParser(__doc__, LAYERS)
    parser.add_argument('--athena', type=Path, nargs='+', default=[],
                        help='One folder per resolution with kh64, kh64-weak and kh64-strong subfolders')
    runMatrix(parser.parse_args(), score)
