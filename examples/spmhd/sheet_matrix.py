"""Compare the NDSPMHD double current sheet with WarpSPH and Athena++."""

from pathlib import Path

import numpy as np

from nd21_2d_reference import CASES, SHEET_STRESS_CASES
from nd21_2d_scores import FIELDS, gridError, snapshot
from nd21_matrix import matrixParser, runMatrix
from sheet_metrics import BOX, FACE, PRIMITIVES, sheetGridMetrics, sheetMetrics, unitSquare
from validate_nd21 import load
from validate_nd21_2d import compare


SHEETS = tuple(key for key, deck in CASES.items() if deck.sheet)


def gridCase(deck):
    if not deck.sheet:
        raise ValueError('The grid reference requires a double current sheet')
    return 'sheet64-long' if deck.end > .5 else 'sheet64'


def gridComparison(data, deck, dumps, *, analysisNx=32):
    """Compare scheduled outputs, retaining exact CT samples and brackets."""
    from nd21_2d_athena import checkSheetInitial

    nx = int(data['nx'])
    x, y = data['x'], data['y']
    times, targetTimes = data['time'], data['targetTime']
    brackets, weights = data['targetBracketTime'], data['targetUpperWeight']
    centers = (np.arange(nx) + .5)*BOX/nx
    if (data['case'] != deck.name or data['divergenceOperator'] != 'faceCenteredCT'
            or data['gamma'] != deck.gamma or data['mu'] != 1. or x.shape != (nx, nx) or y.shape != x.shape
            or not np.array_equal(x, np.broadcast_to(centers[None, :], x.shape))
            or not np.array_equal(y, np.broadcast_to(centers[:, None], y.shape))
            or times[0] != 0. or times[-1] != deck.end
            or not np.array_equal(targetTimes, deck.times) or not np.array_equal(dumps['time'], targetTimes)
            or brackets.shape != (len(targetTimes), 2) or weights.shape != targetTimes.shape
            or np.any((weights < 0.) | (weights > 1.)) or not np.isfinite(weights).all()
            or weights[-1] != 0. or not np.allclose(targetTimes, np.sum(
                brackets * np.column_stack((1.-weights, weights)), axis=1), rtol=1.e-14, atol=0.)):
        raise ValueError('Incompatible double-current-sheet grid, units or clock')
    initial = {k: data[k][0] for k in (*FIELDS, 'vz', 'Bz', *FACE, 'BzFace')}
    checkSheetInitial(dict(initial, x=x, y=y))
    targets = {k: data['target_'+k] for k in (*PRIMITIVES, *FACE, 'divB')}
    errors = []
    for index, t in enumerate(targetTimes):
        row = unitSquare(snapshot(dumps, index))
        grid = unitSquare(dict(x=x, y=y, **{k: targets[k][index] for k in FIELDS}))
        errors.append(dict(time=float(t), **gridError(row, grid)))
    exactTargets = np.array_equal(times, targetTimes) and not weights.any()
    return dict(nx=nx, brackets=brackets.tolist(), weights=weights.tolist(),
                metrics=sheetGridMetrics(data, deck, analysisNx=analysisNx),
                interpolatedMetrics=None if exactTargets else sheetGridMetrics(
                    dict(targets, time=targetTimes, nx=nx, x=x, y=y), deck, analysisNx=analysisNx),
                matchedErrors=errors, endpointErrors={k: errors[-1][k] for k in FIELDS})


def score(case, reference, candidate, args):
    deck = CASES[case]
    if not deck.sheet:
        raise ValueError(f'Expected a current-sheet deck for {case}')
    report = compare(reference, candidate)
    public = load(reference/'release/dumps.npz')
    outputs = load(candidate/'dumps.npz')
    for label, data in [('warpSPH', outputs), ('ndspmhd', public)]:
        report[label]['sheet'] = sheetMetrics(data, deck, analysisNx=args.analysisNx)
    if args.athena:
        grids = {}
        for folder in args.athena:
            with np.load(folder/gridCase(deck)/'reference.npz') as data:
                result = gridComparison(data, deck, outputs, analysisNx=args.analysisNx)
            if result['nx'] in grids:
                raise ValueError('Duplicate grid resolution')
            grids[result['nx']] = result
        report['athena'] = grids
    return report


def parseArgs(argv=None):
    parser = matrixParser(__doc__, SHEETS)
    parser.set_defaults(cases=None)
    parser.add_argument('--stress', action='store_true', help='Run the five conservative-stress comparison cases')
    parser.add_argument('--athena', type=Path, nargs='+', default=[],
                        help='Folders with sheet64 and sheet64-long CT captures for each grid resolution')
    parser.add_argument('--analysis-nx', dest='analysisNx', type=int, default=32,
                        help='Common periodic mesh for the flux-function diagnostic')
    args = parser.parse_args(argv)
    if args.stress and args.cases:
        parser.error('Select either --stress or --cases')
    if args.cases is None:
        args.cases = SHEET_STRESS_CASES if args.stress else tuple(k for k in SHEETS if k not in SHEET_STRESS_CASES)
    return args


if __name__ == '__main__':
    runMatrix(parseArgs(), score)
