"""Match the periodic magnetic blast against NDSPMHD and a separate CT grid."""
import numpy as np

from blast_metrics import blastMetrics, compareBlast
from nd21_2d_reference import CASES
from nd21_2d_scores import FIELDS, gridError, snapshot
from nd21_matrix import matrixParser, runMatrix
from validate_nd21 import load
from validate_nd21_2d import compare


BLASTS = tuple(k for k, d in CASES.items() if d.blast)


def measure(data, deck, *, grid=False):
    """Use the same physical radial bins for each particle and grid pair."""
    if data['time'][0] != 0. or data['time'][-1] != deck.end:
        raise ValueError('The blast comparison requires exact initial and final times')
    if grid and (float(data['gamma']) != deck.gamma or float(data['mu']) != 1.):
        raise ValueError('Incompatible grid equation of state or field units')
    xy = {k: data[k] if grid else data[k][0] for k in ('x', 'y')}
    inner = np.hypot(xy['x'], xy['y']) < .125
    pressure = data['p'][0]
    # The second release density iteration slightly shifts both pressures.
    if (not np.any(inner) or np.all(inner)
            or not np.allclose(pressure, np.where(inner, 100., 1.), rtol=1.e-3)
            or not np.allclose(data['rho'][0], 1., atol=.002, rtol=0.)
            or not np.allclose(data['Bx'][0], 10., rtol=0., atol=1.e-12)
            or any(np.any(data[k][0]) for k in ('By', 'Bz', 'vx', 'vy', 'vz'))):
        raise ValueError('Incorrect initial blast state')
    if grid:
        volume = 1./inner.size
        final = dict(xy, p=data['p'][-1])
    else:
        volume = data['m'][0]/data['rho'][0]
        final = {key: data[key][-1] for key in ('x', 'y', 'm', 'rho', 'p')}
    deposit = np.sum(volume*(pressure-np.median(pressure[~inner])))/(deck.gamma-1.)
    analytic = np.pi*.125**2*99./(deck.gamma-1.)
    front = blastMetrics(dict(final, time=float(deck.end)), center=(0., 0.), fieldDirection=(1., 0.),
                         bounds=deck.bounds.T, radialBin=deck.psep, ambientPressure=1., sourceRadius=.125)
    return dict(front=front, heated=int(inner.sum()), thermalExcess=float(deposit),
                relativeInjectionError=float(deposit/analytic-1.),
                initialPressureRange=[float(pressure.min()), float(pressure.max())])


def score(case, reference, candidate, args):
    deck = CASES[case]
    result = compare(reference, candidate)
    left = measure(load(reference/'release/dumps.npz'), deck)
    dumps = load(candidate/'dumps.npz')
    right = measure(dumps, deck)
    matched = compareBlast(left['front'], right['front'])
    radii = [abs(d['delta']) for d in matched['directions'].values() if d['delta'] is not None]
    matched.update(measuredDirections=len(radii), withinSpacing=max(radii) <= deck.psep if radii else None)
    blast = dict(ndspmhd=left, warpSPH=right, matched=matched, grids={})
    for path in args.athena:
        with np.load(path) as data:
            nx = int(data['nx'])
            if data['case'] != deck.name or data['divergenceOperator'] != 'faceCenteredCT':
                raise ValueError('Expected the magnetized blast with constrained transport')
            if nx in blast['grids'] or data['x'].shape != (nx, nx):
                raise ValueError('Expected a distinct square reference grid')
            grid = measure(data, deck, grid=True)
            endpoint = {key: data[key][-1] for key in FIELDS}
            endpoint.update(x=data['x'], y=data['y'])
            grid['errors'] = gridError(snapshot(dumps, -1), endpoint)
            grid['comparison'] = compareBlast(grid['front'], right['front'])
            blast['grids'][nx] = grid
    return dict(result, blast=blast)


if __name__ == '__main__':
    from pathlib import Path
    parser = matrixParser(__doc__, BLASTS)
    parser.add_argument('--athena', type=Path, nargs='+', default=[])
    runMatrix(parser.parse_args(), score)
