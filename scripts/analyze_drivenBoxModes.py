#!/usr/bin/env python3
"""Measure a resolved velocity-energy budget for the four exact box modes.

Like analyze_turbulenceBudget.py, this CPU analysis reads input.json,
forcing.pt and particle samples/*.npz. It uses the actual retained times.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_turbulenceBudget import PeriodicBudget, average, depositConservative, digest
from audit_drivenForcing import evaluate, independent

BOX = ([1, -1, 0, 0], [0, 0, 1, -1])
RATE_TERMS = ('force', 'pressure', 'advection', 'observationStress')


def modal_rates(engine, grid):
    """Project each primitive-velocity rate onto the observed box velocity."""
    rho, v, pressure = (grid[k] for k in ('density', 'velocity', 'pressure'))
    momentum = rho[..., None]*v
    advective = momentum[..., :, None]*v[..., None, :]
    stress = grid['momentumFlux'] - advective

    def modes(value):
        return np.fft.fftn(value, axes=engine.axes)[BOX]/rho.size

    box_velocity = modes(v)

    def project(momentum_rate):
        return float(np.vdot(box_velocity, modes(momentum_rate/rho[..., None])).real)

    div_mass = sum(engine.derivative(momentum[..., j], j) for j in engine.axes)
    div_advective = sum(engine.derivative(advective[..., j], j) for j in engine.axes)
    div_stress = sum(engine.derivative(stress[..., j], j) for j in engine.axes)
    grad_pressure = np.stack([engine.derivative(pressure, j) for j in engine.axes], axis=-1)
    fluctuation = v - v.mean(axis=engine.axes)
    return {
        'boxEnergy': float(.5*np.vdot(box_velocity, box_velocity).real),
        'totalVolumeVelocityEnergy': float(.5*np.sum(fluctuation**2, axis=-1).mean()),
        'force': project(grid['forceDensity']),
        'pressure': project(-grad_pressure),
        'advection': project(v*div_mass[..., None] - div_advective),
        'observationStress': project(-div_stress),
    }


def window_budget(series, window):
    """Integrate sampled rates over an actual-time window."""
    t = series['t']
    lo, hi = window
    if np.any(np.diff(t) <= 0) or not t[0] <= lo < hi <= t[-1]:
        raise ValueError('chronological observations must bracket the assessment window')
    duration = hi-lo
    rates = {k: average(t, series[k], lo, hi) for k in RATE_TERMS}
    energies = np.interp([lo, hi], t, series['boxEnergy'])
    observed = float(energies[1] - energies[0])
    return {
        'window': list(window),
        'observedBoxEnergyChange': observed,
        'integratedModalBudget': {k: rate*duration for k, rate in rates.items()},
        'residual': observed-duration*sum(rates.values()),
        'meanRates': rates,
        'meanBoxEnergy': average(t, series['boxEnergy'], lo, hi),
        'meanTotalVolumeVelocityEnergy': average(t, series['totalVolumeVelocityEnergy'], lo, hi),
    }


def snapshot_clock(paths):
    times = []
    for file in paths:
        with np.load(file, allow_pickle=False) as sample:
            times.append(float(sample['t']))
    t = np.asarray(times)
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('need at least two finite chronological snapshot times')
    return t


def analyze(run, output, grid_size=32, radius=None, stride=1, window=None):
    config = json.loads((run/'input.json').read_text())
    simulation, params = config['simulation'], config['params']
    length = float(simulation['L'])
    state = torch.load(run/'forcing.pt', map_location='cpu', weights_only=True)
    forcing = state['parameters']
    if forcing['dim'] != 2 or forcing['length'] != length or simulation.get('dim', 2) != 2:
        raise ValueError('the input and forcing checkpoint must describe the same 2D square')
    declared = {'seed': 'seed', 'kMin': 'kMin', 'kMax': 'kMax',
                'accelerationRMS': 'accelerationRMS', 'forcingInterval': 'updateInterval',
                'correlationTime': 'correlationTime', 'solenoidalWeight': 'solenoidalWeight'}
    for parameter, checkpoint_key in declared.items():
        if parameter in params and params[parameter] != forcing.get(checkpoint_key):
            raise ValueError(f'forcing checkpoint does not match declared {parameter}')
    if grid_size < 8 or stride < 1:
        raise ValueError('need grid size >= 8 and stride >= 1')
    radius = 2*length/grid_size if radius is None else radius
    engine = PeriodicBudget((grid_size, grid_size), length)
    paths = sorted((run/'samples').glob('*.npz'))
    times = snapshot_clock(paths)
    lo, hi = (times[0], times[-1]) if window is None else window
    if not times[0] <= lo < hi <= times[-1]:
        raise ValueError('retained times do not cover the assessment window')

    indices = np.arange(0, len(times), stride)
    if indices[-1] != len(times)-1:
        indices = np.r_[indices, len(times)-1]
    selected_times = times[indices]
    left = max(0, np.searchsorted(selected_times, lo, side='right')-1)
    right = np.searchsorted(selected_times, hi, side='left')
    selected = indices[left:right+1]
    interval = forcing['updateInterval']
    last_knot = int(np.floor(times[selected[-1]]/interval)) + 1
    if last_knot >= len(state['knots']):
        raise ValueError('forcing checkpoint does not cover the last observation')
    rows, input_hashes = [], {}
    for count, index in enumerate(selected, start=1):
        path = paths[index]
        input_hashes[path.name] = digest(path)
        t = times[index]
        with np.load(path, allow_pickle=False) as sample:
            x, m, v, rho, p, u = (sample[k] for k in
                ('positions', 'masses', 'velocities', 'densities', 'pressures', 'internalEnergies'))
        modes, coefficients = independent(state, t)
        a, _ = evaluate(np.remainder(x.astype(np.float64), length), modes, coefficients, length)
        if params.get('removeMeanAcceleration', True):
            a -= np.average(a, axis=0, weights=m)
        observed = depositConservative(x, m, v, rho, p, u, a, gridSize=grid_size,
                                       length=length, radius=radius)
        meta = observed['metadata']
        error = meta['maxExtensiveConservationError']
        if meta['emptyCellFraction'] or error > 1e-11:
            raise ValueError(f'incomplete or nonconservative observation in {path}')
        rows.append({'t': t, 'observationConservationError': error,
                     'particleForcePower': meta['sourcePower'], **modal_rates(engine, observed)})
        if count % 100 == 0:
            print(f'{run.name} observed {count}/{len(selected)} through t={t:.6g}', flush=True)
    series = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    report = dict(window_budget(series, (lo, hi)), path=str(run), dimension=2, length=length,
        grid=grid_size, radius=radius, sampleStride=stride, samples=len(rows),
        observedTimeRange=[float(series['t'][0]), float(series['t'][-1])],
        sampleHashes=input_hashes, inputSHA256=digest(run/'input.json'),
        forcingSHA256=digest(run/'forcing.pt'),
        rateConvention='Positive terms feed volume-weighted velocity energy in the four exact box modes.',
        residualScope='Observed change minus integrated force, pressure, advection and observation-stress rates.')
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'box-rates.npz', **series)
    (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(run=run.name, samples=len(rows), **window_budget(series, (lo, hi)))), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--grid', type=int, default=32)
    parser.add_argument('--radius', type=float, help='Observation radius in physical units. Default is two grid spacings.')
    parser.add_argument('--stride', type=int, default=1, help='Keep every Nth sample and the final sample.')
    parser.add_argument('--window', type=float, nargs=2, metavar=('LO', 'HI'), help='Actual-time interval. Default is the full record.')
    args = parser.parse_args()
    if len({run.name for run in args.runs}) != len(args.runs):
        parser.error('run directories must have distinct names')
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = [analyze(run.resolve(), args.output/run.name, args.grid, args.radius,
                         args.stride, args.window) for run in args.runs]
    (args.output/'summary.json').write_text(json.dumps(summaries, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
