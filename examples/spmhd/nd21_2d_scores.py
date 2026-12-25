"""Periodic particle, grid and divergence comparisons on actual accepted snapshots."""
import argparse
import json
from pathlib import Path

import numpy as np

from nd21_2d_reference import CASES, GAMMA
from validate_nd21 import load


FIELDS = ('rho', 'p', 'vx', 'vy', 'Bx', 'By')
CONTROLS = ('ot16', 'ot32', 'ot32-half', 'ot64')


def stencil(x, y, n):
    """Cell-centred cloud-in-cell weights on the unit periodic square."""
    u, v = n*(x+.5) - .5, n*(y+.5) - .5
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u-i, v-j
    for di, wi in enumerate((1.-a, a)):
        for dj, wj in enumerate((1.-b, b)):
            yield ((j+dj) % n)*n + (i+di) % n, wi*wj


def interpolate(field, x, y):
    return sum(weight*field.ravel()[k] for k, weight in stencil(x, y, len(field)))


def coarseMap(row, n=8):
    """Volume-weighted primitive averages. Both solvers use the same deposition."""
    volume = row['m']/row['rho'] if 'm' in row else np.ones_like(row['rho'])
    pairs = list(stencil(row['x'].ravel(), row['y'].ravel(), n))

    def deposit(data):
        return sum(np.bincount(idx, weights=w*data.ravel(), minlength=n*n) for idx, w in pairs)
    weight = deposit(volume)
    if np.any(weight <= 0.):
        raise ValueError('Empty coarse comparison cell')
    return {k: (deposit(volume*row[k])/weight).reshape(n, n) for k in FIELDS}


def gridError(row, grid):
    """No shock registration. Report absolute MAEs with distinct measures."""
    volume = row['m']/row['rho']
    coarse, target = coarseMap(row), coarseMap(grid)
    result = {}
    for k in FIELDS:
        delta = np.abs(row[k]-interpolate(grid[k], row['x'], row['y']))
        result[k] = dict(volumeMAE=float(np.average(delta, weights=volume)),
                         coarseMAE=float(np.mean(abs(coarse[k]-target[k]))))
    return result


def freshDivergence(row, config):
    """Recompute all three operators from the accepted state without stepping it."""
    import torch
    import warp as wp
    from warpSPH.modules.spmhd.neighbors import SPMHDNeighbors, warpView
    from warpSPH.modules.spmhd.rates import launchRates
    from warpSPH.sample.spmhd import sampleSPMHD
    from warpSPH.systems.spmhd import SPMHDUpdate
    from warpSPH.utils.cudaGraph import forkedStream

    state = sampleSPMHD(config)
    def restore(tensor, *keys):
        data = np.column_stack([row[k] for k in keys]) if tensor.ndim == 2 else row[keys[0]]
        tensor.copy_(torch.from_numpy(data))
    restore(state.positions, 'x', 'y')
    restore(state.velocities, 'vx', 'vy', 'vz')
    restore(state.field, 'Bx', 'By', 'Bz')
    for name, key in [('masses', 'm'), ('densities', 'rho'), ('smoothingLengths', 'h'),
                      ('internalEnergies', 'u'), ('viscosity', 'alpha'), ('resistivity', 'alphaB'),
                      ('cleaning', 'phi' if config.cleanSigma is not None else 'psi')]:
        restore(getattr(state, name), key)
    restore(state.omega, 'gradh')
    state.omega.reciprocal_()
    state.supports.copy_(state.smoothingLengths*config.radius)
    if config.imhd == 1:
        state.field.div_(state.densities[:, None])
    rates = SPMHDUpdate.allocate(state)
    restore(rates.drhodt, 'drho')
    with forkedStream({}, 'accepted divergence', state.positions.device):
        neighbors = SPMHDNeighbors(state, config, maxSupport=6.*config.psep)
        supports = warpView(state.supports)
        neighbors.buildGrid(warpView(state.positions), supports)
        neighbors.collect(supports)
        launchRates(state, config, neighbors, rates)
    if int(wp.to_torch(neighbors.status)[0]):
        raise RuntimeError('Invalid accepted-state neighborhood')
    b2 = state.magneticField(config).square().sum(dim=1)
    volume = state.masses/state.densities
    def stats(value):
        normalized = state.smoothingLengths*value.abs()/b2.sqrt().clamp_min(1.e-14)
        weighted = ((volume*(state.smoothingLengths*value).square()).sum()/(volume*b2).sum()).sqrt()
        return dict(mean=float(normalized.mean()), peak=float(normalized.max()),
                    p99=float(torch.quantile(normalized, .99)), fieldWeightedRMS=float(weighted))
    return dict(release=stats(rates.divergence), difference=stats(rates.cleaningDivergence),
                symmetric=stats(rates.symmetricDivergence))


def snapshot(series, index):
    return {name: data[index] for name, data in series.items()}


def target(grid, time):
    index, = np.flatnonzero(grid['targetTime'] == time)
    return dict(x=grid['x'], y=grid['y'], **{k: grid['target_'+k][index] for k in FIELDS})


def evaluate(folder, grid):
    from warpSPH.configurations.spmhd import SPMHDConfig

    settings = json.loads((folder/'case.json').read_text())
    config = SPMHDConfig(**settings['config'])
    case = settings['case']
    data = load(folder/'dumps.npz')
    report = json.loads((folder/'comparison.json').read_text())
    if not np.array_equal(data['time'], CASES[case].times) or report['case'] != case:
        raise ValueError('Inconsistent case or dump times')
    result = {}
    for t in (.1, .15, .5, 1.):
        if t > config.endTime:
            continue
        i, = np.flatnonzero(data['time'] == t)
        row = snapshot(data, i)
        point = dict(divergence=freshDivergence(row, config))
        if t <= .5:
            point['athena'] = gridError(row, target(grid, t))
        result[str(t)] = point
    return result


def compare(root, athena):
    grid = load(athena)
    n = int(grid['nx'])
    if (grid['mu'] != 1. or grid['gamma'] != GAMMA or grid['time'][-1] != .5
            or grid['x'].shape != (n, n) or grid['targetUpperWeight'][-1] != 0.
            or not np.array_equal(grid['targetTime'], [0., .1, .15, .5])):
        raise ValueError('Wrong independent grid reference')
    baseline = load(root/'ot32/warp/dumps.npz')
    legacy = load(root/'ot32-psi/warp/dumps.npz')
    for k in ('x', 'y', 'm', 'rho', 'u', 'vx', 'vy', 'vz', 'Bx', 'By', 'Bz', 'divB', 'step', 'time'):
        if not np.array_equal(legacy[k], baseline[k]):
            raise ValueError(f'Legacy control changed physical output {k}')
    if np.max(abs(legacy['psi'])) == 0.:
        raise ValueError('The release psi control did not evolve')
    results = {}
    for case in CONTROLS:
        base = root/case/'warp'
        variant = root/case/'constrained'
        a, b = [json.loads((f/'comparison.json').read_text()) for f in (base, variant)]
        if not all(a['gates'].values()) or not all(b['gates'].values()) or b['cleanSigma'] is None:
            raise ValueError(f'Missing qualified baseline or constrained control in {case}')
        settings = [json.loads((f/'case.json').read_text())['config'] for f in (base, variant)]
        if any(v != settings[1][k] for k, v in settings[0].items() if k != 'cleanSigma'):
            raise ValueError('Changed parameters in cleaning comparison')
        improvement = {k: b['warpSPH'][k] < a['warpSPH'][k] for k in ('divTimeMean', 'divFinalMean')}
        results[case] = dict(baseline=evaluate(base, grid), constrained=evaluate(variant, grid),
                             improved=improvement)
        print(case, improvement, flush=True)
    if (root/'morstang/warp/comparison.json').exists():
        results['morstang'] = dict(baseline=evaluate(root/'morstang/warp', grid))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--athena', type=Path, required=True)
    args = parser.parse_args()
    summary = compare(args.root, args.athena)
    (args.root/'scores.json').write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n')
