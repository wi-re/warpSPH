"""Manufactured controls for offline box-mode rates and time integration."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

# Analysis scripts import their sibling CPU utilities as top-level modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import analyze_drivenBoxModes as BOX
finally:
    sys.path.pop(0)


def field():
    n = 32
    phase = 2*np.pi*(np.arange(n)[:, None]+.5)/n
    velocity = np.zeros((n, n, 2))
    velocity[..., 0] = np.sin(phase)
    return BOX.PeriodicBudget((n, n), 1.), phase, velocity


def test_exact_box_energy_force_pressure_and_observation_stress():
    engine, phase, v = field()
    rho = np.ones(engine.shape)
    pressure = rho + .2*np.cos(phase)
    momentum_flux = v[..., :, None]*v[..., None, :]
    momentum_flux[..., 0, 0] += .1*np.cos(phase)
    rates = BOX.modal_rates(engine, dict(density=rho, velocity=v, pressure=pressure,
        momentumFlux=momentum_flux, forceDensity=2*v))
    assert rates['boxEnergy'] == pytest.approx(.25)
    assert rates['force'] == pytest.approx(1.)
    assert rates['pressure'] == pytest.approx(.2*np.pi)
    assert rates['advection'] == pytest.approx(0., abs=1e-14)
    assert rates['observationStress'] == pytest.approx(.1*np.pi)


def test_second_harmonic_advects_energy_into_the_box_mode():
    engine, phase, v = field()
    v[..., 0] += .6*np.sin(2*phase)
    rho = np.ones(engine.shape)
    rates = BOX.modal_rates(engine, dict(density=rho, velocity=v, pressure=rho,
        momentumFlux=v[..., :, None]*v[..., None, :], forceDensity=np.zeros_like(v)))
    # -u du/dx contains (0.6 * 2π / 2) sin(x) in its fundamental.
    assert rates['boxEnergy'] == pytest.approx(.25)
    assert rates['advection'] == pytest.approx(.3*np.pi)
    assert rates['pressure'] == rates['force'] == rates['observationStress'] == 0.


def test_irregular_time_window_uses_interpolated_energy_and_rate_integrals():
    t = np.array([0., .17, .9, 1.37, 2.])
    series = dict(t=t, boxEnergy=2*t, totalVolumeVelocityEnergy=3*t,
                  force=.25*t, pressure=-.25*t, advection=np.ones_like(t)*1.5,
                  observationStress=np.ones_like(t)*.5)
    result = BOX.window_budget(series, (.4, 1.7))
    assert result['observedBoxEnergyChange'] == pytest.approx(2.6)
    assert result['integratedModalBudget']['force'] == pytest.approx(.25*(1.7**2-.4**2)/2)
    assert result['residual'] == pytest.approx(0., abs=1e-14)


def test_analysis_uses_retained_actual_times_and_checks_forcing(tmp_path):
    run = tmp_path/'run'
    samples = run/'samples'
    samples.mkdir(parents=True)
    times = np.array([0., .21, .7, 1.03, 1.4, 2.])
    axis = (np.arange(8)+.5)/8
    positions = np.stack(np.meshgrid(axis, axis, indexing='ij'), axis=-1).reshape(-1, 2)
    velocity = np.column_stack((np.sin(2*np.pi*positions[:, 0]), np.zeros(len(positions))))
    mass = np.full(len(positions), 1/len(positions))
    ones = np.ones_like(mass)
    for index, t in enumerate(times):
        np.savez(samples/f'{index:05d}.npz', t=t, positions=positions, masses=mass,
                 velocities=t*velocity, densities=ones, pressures=ones, internalEnergies=ones)
    params = dict(seed=1234, kMin=1, kMax=2, accelerationRMS=0.)
    (run/'input.json').write_text(json.dumps(dict(simulation=dict(L=1., dim=2), params=params)))
    forcing = dict(parameters=dict(**params, length=1., dim=2, updateInterval=.125, solenoidalWeight=1.),
                   knots=torch.zeros((18, 2, 6, 2), dtype=torch.float64))
    torch.save(forcing, run/'forcing.pt')

    output = tmp_path/'analysis'
    result = BOX.analyze(run, output, grid_size=8, stride=2, window=(.3, 1.6))
    assert result['samples'] == 4
    assert result['observedTimeRange'] == [0., 2.]
    assert result['integratedModalBudget']['force'] == 0.
    with np.load(output/'box-rates.npz', allow_pickle=False) as rates:
        expected_times = times[[0, 2, 4, 5]]
        np.testing.assert_array_equal(rates['t'], expected_times)
        expected_change = np.diff(np.interp([.3, 1.6], expected_times, rates['boxEnergy']))[0]
        assert result['observedBoxEnergyChange'] == pytest.approx(expected_change)

    forcing['parameters']['seed'] = 5678
    torch.save(forcing, run/'forcing.pt')
    with pytest.raises(ValueError, match='declared seed'):
        BOX.analyze(run, tmp_path/'bad', grid_size=8)
