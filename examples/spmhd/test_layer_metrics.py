"""Verification of the layer diagnostics on known snapshots."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from layer_metrics import WAVENUMBER, layerMetrics


KH = SimpleNamespace(layer=True, contact=False, layerBx=.05)
CONTACT = SimpleNamespace(layer=True, contact=True, psep=1. / 32)


def test_kh_mode_sign_quadrature_and_energy():
    x = -.5 + (np.arange(32) + .5) / 32.
    phase = WAVENUMBER * (x + .5)
    lower, upper = .025 * np.sin(phase), -.05 * np.sin(phase)
    fields = dict(x=np.tile(x, 2), vy=np.r_[lower, upper],
                  y=np.repeat([-.25, .25], 32), m=np.ones(64),
                  rho=np.repeat([1., 2.], 32))
    dumps = dict(time=np.array([0.]), **{k: v[None, :] for k, v in fields.items()})
    row = layerMetrics(dumps, KH)['profiles'][0]
    assert row['mode']['lower']['amplitude'] == pytest.approx(.025)
    assert row['mode']['lower']['phaseRadians'] == pytest.approx(np.pi / 2.)
    assert row['mode']['upper']['amplitude'] == pytest.approx(.05)
    assert row['mode']['upper']['phaseRadians'] == pytest.approx(-np.pi / 2.)
    assert row['mode']['combined']['amplitude'] == pytest.approx((2 * .025 + .05) / 3.)
    assert row['normalKineticEnergy'] == pytest.approx(8. * (.025**2 + .05**2))
    assert row['peakNormalKineticEnergyDensity'] == pytest.approx(np.max(upper**2))
    # Weighting by distance attenuates a second row with no mode signal.
    dumps = dict(time=dumps['time'], **{
        k: np.concatenate([v, v], axis=1) for k, v in dumps.items() if k != 'time'})
    dumps['y'][:, 64:] += .02
    dumps['vy'][:, 64:] = 0.
    row = layerMetrics(dumps, KH)['profiles'][0]
    assert row['mode']['lower']['amplitude'] == pytest.approx(.025 / (1. + np.exp(-.02 * WAVENUMBER)))


def test_kh_robust_growth_and_decay_with_missing_layer():
    times = np.arange(7) * .035
    x, y = np.meshgrid(-.5 + (np.arange(24) + .5) / 24., [-.25, .25])
    shape = (times.size, x.size)
    signal = np.sin(WAVENUMBER * (x.ravel() + .5)) * np.repeat([1., -1.], 24)
    for rate in (4., -4.):
        amplitude = .025 * np.exp(rate * times)
        amplitude[2] *= 30.
        dumps = dict(time=times, x=np.tile(x.ravel(), (times.size, 1)), y=np.tile(y.ravel(), (times.size, 1)),
                     vy=amplitude[:, None] * signal, m=np.ones(shape), rho=np.ones(shape))
        dumps['y'][-1] = .25
        result = layerMetrics(dumps, KH)
        combined = result['summary']['mode']['combined']
        assert combined['logSlope'] == pytest.approx(rate)
        assert combined['logSlopeSamples'] == 6
        assert combined['finalOverInitial'] is None
        assert result['profiles'][-1]['mode']['lower'] is None
        assert result['profiles'][-1]['mode']['combined'] is None
        json.dumps(result, allow_nan=False)


def contactDumps():
    dx = CONTACT.psep
    y = -.5 + (np.arange(32) + .5) * dx
    center = np.where(y < 0., -.25, .25)
    direction = np.where(y < 0., 1., -1.)
    shape = (2, y.size)
    y = np.stack([y, y])
    # The second snapshot has a translated, widened linear ramp across both contacts.
    density = 1. + np.clip(.5 + direction * (y - center - np.array([0., dx])[:, None])
                           / np.array([dx, 4. * dx])[:, None], 0., 1.)
    field = np.where(density >= 1.5, 1.5, .5)
    velocity = np.stack([np.zeros(y.shape[1]), np.full(y.shape[1], -.1)])
    return dict(time=np.array([0., .035]), y=y, m=density * dx,
                rho=density, vy=velocity, p=2.625 - .5 * field**2,
                Bx=field, By=np.zeros(shape), Bz=np.zeros(shape))


def test_contact_pressure_motion_and_density_width():
    dumps = contactDumps()
    dumps['p'][1] += .03
    dumps['dvy'] = np.full_like(dumps['vy'], -.2)
    result = layerMetrics(dumps, CONTACT)
    assert result['totalPressureTarget'] == 2.625
    summary = result['summary']
    assert summary['totalPressure']['initialRms'] == 0.
    assert summary['totalPressure']['finalRms'] == pytest.approx(.03)
    assert summary['normalVelocity']['peakRms'] == pytest.approx(.1)
    assert summary['normalAcceleration']['peakAbs'] == .2
    for name in ('lower', 'upper'):
        point = summary['interface'][name]
        assert point['initialWidth'] == pytest.approx(.8 * CONTACT.psep)
        assert point['finalDisplacement'] == pytest.approx(CONTACT.psep)
        # The 10% and 90% thresholds straddle partially filled end intervals.
        assert point['finalWidth'] == pytest.approx(3.4 * CONTACT.psep)
        assert point['finalBroadening'] == pytest.approx(2.6 * CONTACT.psep)


def test_contact_leaves_missing_measurements_unavailable():
    dumps = contactDumps()
    # Exclude the dense half of the profile, so neither interface is bracketed.
    keep = np.abs(dumps['y'][0]) > .25 + 2. * CONTACT.psep
    sparse = dict(time=dumps['time'], **{k: v[:, keep] for k, v in dumps.items() if k != 'time'})
    result = layerMetrics(sparse, CONTACT)
    assert result['summary']['normalAcceleration'] is None
    for name in ('lower', 'upper'):
        interface = result['summary']['interface'][name]
        assert interface['validSamples'] == dict(location=0, width=0)
        assert interface['peakAbsDisplacement'] is None
        assert interface['peakBroadening'] is None
    json.dumps(result, allow_nan=False)


def test_contact_material_rows_follow_translation_through_the_periodic_seam():
    dumps = contactDumps()
    shift = .375
    dumps['y'][1] = (dumps['y'][1] + shift + .5) % 1. - .5
    result = layerMetrics(dumps, CONTACT)
    for name in ('lower', 'upper'):
        points = [p['materialInterface'][name] for p in result['profiles']]
        assert points[0]['meanSeparation'] == pytest.approx(CONTACT.psep)
        assert points[1]['meanSeparationChange'] == pytest.approx(0.)
        assert points[1]['envelopeSeparationChange'] == pytest.approx(0.)
        assert points[1]['rowBroadening'] == pytest.approx(0.)
        for side in ('inner', 'outer'):
            row = points[1][side]
            assert row['particles'] == 1
            assert row['meanDisplacement'] == pytest.approx(shift)
            assert row['rmsDisplacement'] == pytest.approx(shift)


def test_contact_material_row_spread_and_projected_overlap():
    dx = CONTACT.psep
    dumps = contactDumps()
    for key, values in dumps.items():
        if key != 'time':
            dumps[key] = np.repeat(values, 2, axis=1)
    # Corrugate the two outer rows in opposite global directions with an
    # unchanged centroid. Each row's tip extends beyond the local inner row.
    for center, sense in ((-.25, 1.), (.25, -1.)):
        outer = dumps['y'][0] == center - sense * .5 * dx
        dumps['y'][1, outer] += np.array([-sense, sense]) * 1.5 * dx
    # Eliminate density crossings at the second snapshot. Particle geometry
    # remains available independently of the density diagnostic.
    dumps['rho'][1] = 1.5
    result = layerMetrics(dumps, CONTACT)
    for name in ('lower', 'upper'):
        assert result['summary']['interface'][name]['finalWidth'] is None
        material = result['summary']['materialInterface'][name]
        assert material['finalMeanSeparationChange'] == pytest.approx(0.)
        assert material['finalEnvelopeSeparation'] == pytest.approx(-.5 * dx)
        assert material['finalRowBroadening'] == pytest.approx(1.5 * dx / np.sqrt(2.))
        assert material['peakRmsDisplacement'] == pytest.approx(dict(outer=1.5 * dx, inner=0.))
    json.dumps(result, allow_nan=False)


def test_contact_material_baseline_requires_startup_snapshot():
    dumps = contactDumps()
    later = {key: values[1:] for key, values in dumps.items()}
    result = layerMetrics(later, CONTACT)
    assert all(value is None for value in result['summary']['materialInterface'].values())
