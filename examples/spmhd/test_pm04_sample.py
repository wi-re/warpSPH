"""Static checks against the Paper I shock-tube initial conditions."""
import pytest
import torch
from warpSPHCore import KernelFunctions, SupportScheme, get_torch_precision

from warpSPH.sample.pm04 import SWITCH_LEFT_SPACING, SWITCH_PARTICLES, brioWuPM04, switchOnPM04
from warpSPH.systems.pm04 import thermalEnergy


pytestmark = pytest.mark.skipif(get_torch_precision() != torch.float64, reason='Paper I uses FP64')


@pytest.mark.parametrize(('nominal', 'count'), [(804, 804), (402, 402), (1600, 1599)])
def test_pm04_generated_particles_satisfy_the_centered_spacing(nominal, count):
    system, config = brioWuPM04(nominal)
    state = system.state
    x = state.positions[:, 0]
    dx = 0.0007 * 804 / nominal
    assert len(x) == config.nx == state.UIDcounter == count
    assert config.dx == dx
    assert x.dtype == config.dtype == torch.float64
    assert config.dim == 1 and not config.domain.periodic.any()
    torch.testing.assert_close(config.domain.min, x.new_tensor([-0.5]), rtol=0, atol=0)
    torch.testing.assert_close(config.domain.max, x.new_tensor([0.5]), rtol=0, atol=0)
    torch.testing.assert_close(x[:2], x.new_tensor([-0.5 + dx / 2, -0.5 + 1.5 * dx]), rtol=0, atol=0)
    assert torch.all(x.diff() > 0) and x[-1] <= 0.5
    assert x[-2] + 2 * dx / state.densities[-1] > 0.5
    torch.testing.assert_close(state.masses, x.new_full(x.shape, dx), rtol=0, atol=0)
    centered_mass = state.densities[1:-1] * (x[2:] - x[:-2]) / 2
    torch.testing.assert_close(centered_mass, state.masses[1:-1], rtol=0, atol=4e-16)
    torch.testing.assert_close(state.supports * state.densities, 3 * state.masses, rtol=4e-16, atol=0)


def test_pm04_figure_spacing_and_fixed_faces():
    system, config = brioWuPM04()
    state = system.state
    x = state.positions[:, 0]
    assert config.kernel == KernelFunctions.CubicSpline and config.n_h == 3.
    assert config.supportMode == SupportScheme.KernelMeanSymmetric
    assert config.supportVolumeClamp == 'off' and config.cflFactor == 0.8
    assert not config.calibrateNormalization and not config.densityCorrection.enabled
    assert system.t == 0 and system.midpointDerivative is None
    assert system.domain is config.domain
    assert len(x) == 804
    assert x[-1].item() == pytest.approx(0.499177890162426, abs=2e-13)
    # Last two one-sided intervals straddle the exact centered spacing 0.0056.
    right_gaps = x[-3:].diff()
    assert right_gaps[0] < 0.0056 < right_gaps[1]
    assert right_gaps.mean().item() == pytest.approx(0.0056, abs=1e-15)
    expected_fixed = (state.UIDs < 6) | (state.UIDs >= 798)
    assert state.fixed.dtype == torch.bool and torch.equal(state.fixed, expected_fixed)
    assert torch.equal(state.UIDs, torch.arange(804, dtype=torch.int32))
    assert state.kinds.count_nonzero() == state.materials.count_nonzero() == 0


def test_pm04_smooths_thermal_energy_before_constructing_total_energy():
    system, _ = brioWuPM04()
    state = system.state
    x = state.positions[:, 0]
    assert state.velocities.shape == state.magneticField.shape == (804, 3)
    assert state.velocities.count_nonzero() == 0
    transition = x.abs() < 0.02
    exp_x = (x[transition] / 0.0028).exp()
    expected_density = (1. + 0.125 * exp_x) / (1. + exp_x)
    expected_u = (1. + 0.8 * exp_x) / (1. + exp_x)
    expected_by = (1. - exp_x) / (1. + exp_x)
    u = state.specificTotalEnergies - state.magneticField.square().sum(dim=1) / (2 * state.densities)
    p = u * state.densities
    torch.testing.assert_close(state.densities[transition], expected_density, rtol=3e-15, atol=3e-15)
    torch.testing.assert_close(u[transition], expected_u, rtol=3e-15, atol=3e-15)
    torch.testing.assert_close(p[transition], expected_u * expected_density, rtol=3e-15, atol=3e-15)
    torch.testing.assert_close(state.magneticField[transition, 1], expected_by, rtol=3e-15, atol=3e-15)
    torch.testing.assert_close(p[[0, -1]], x.new_tensor([1., 0.1]), rtol=0, atol=2e-16)
    torch.testing.assert_close(state.magneticField[:, 0], torch.full_like(x, 0.75), rtol=0, atol=0)
    torch.testing.assert_close(state.magneticField[[0, -1], 1], x.new_tensor([1., -1.]), rtol=0, atol=0)
    assert state.magneticField[:, 2].count_nonzero() == 0
    torch.testing.assert_close(state.dissipation, torch.full_like(x, 0.05), rtol=0, atol=0)


def test_pm04_midpoint_diagnostic_has_uniform_plateaus_and_known_centered_residual():
    from pm04_spacing import brioWuPM04Midpoint

    system, config = brioWuPM04Midpoint()
    state = system.state
    x = state.positions[:, 0]
    assert len(x) == config.nx == 804 and torch.all(x.diff() > 0)
    assert x[-1].item() == pytest.approx(0.49920929685364146, abs=2e-13)
    for tail, spacing in ((x[:12], 0.0007), (x[-12:], 0.0056)):
        torch.testing.assert_close(tail.diff(), x.new_full((11,), spacing), rtol=0, atol=1e-15)
    residual = state.densities[1:-1] * (x[2:] - x[:-2]) / (2 * state.masses[1:-1]) - 1
    assert residual.abs().max().item() == pytest.approx(0.028916248370393305, abs=1e-12)
    assert x[1:-1][residual.abs().argmax()].abs() < 0.02
    baseline, _ = brioWuPM04()
    assert torch.equal(state.fixed, baseline.state.fixed)
    assert torch.equal(state.masses, baseline.state.masses)


def test_pm04_switch_on_initializes_published_states_and_centered_spacing():
    system, config = switchOnPM04()
    s = system.state
    x = s.positions[:, 0]
    assert len(x) == config.nx == SWITCH_PARTICLES == 800
    assert config.dx == SWITCH_LEFT_SPACING == 0.00075
    assert s.gamma == 5 / 3 and s.dissipationFloor == 0.05 and not s.constantDissipation
    assert x[0].item() == -0.499625
    assert x[-1].item() == pytest.approx(0.49792710342419877, abs=2e-13)
    assert torch.all(x.diff() > 0) and x[-1] <= 0.5
    assert x[-2] + 2 * config.dx / s.densities[-1] > 0.5
    assert torch.equal(s.fixed, (s.UIDs < 6) | (s.UIDs >= 794))
    torch.testing.assert_close(s.masses, torch.full_like(x, config.dx), rtol=0, atol=0)
    torch.testing.assert_close(s.densities[1:-1] * (x[2:] - x[:-2]) / 2,
                               s.masses[1:-1], rtol=0, atol=4e-16)
    torch.testing.assert_close(s.supports * s.densities, 3 * s.masses, rtol=4e-16, atol=0)

    u = thermalEnergy(s)
    pressure = (s.gamma - 1) * s.densities * u
    near = x.abs() < 0.02
    exponential = (x[near] / 0.001875).exp()
    torch.testing.assert_close(s.densities[near], (1 + 0.2 * exponential) / (1 + exponential))
    torch.testing.assert_close(u[near], (1.5 + 0.75 * exponential) / (1 + exponential))
    torch.testing.assert_close(s.magneticField[near, 1], 1 / (1 + exponential))
    torch.testing.assert_close(s.densities[[0, -1]], x.new_tensor([1., 0.2]), rtol=0, atol=0)
    torch.testing.assert_close(pressure[[0, -1]], x.new_tensor([1., 0.1]), rtol=0, atol=3e-16)
    assert torch.equal(s.magneticField[:, 0], torch.ones_like(x))
    assert not s.velocities.any() and not s.magneticField[:, 2].any()
    assert torch.equal(s.dissipation, torch.full_like(x, 0.05))


def test_pm04_switch_on_midpoint_changes_only_placement():
    from pm04_spacing import switchOnPM04Midpoint

    centered, _ = switchOnPM04()
    sample, config = switchOnPM04Midpoint()
    s = sample.state
    x = s.positions[:, 0]
    assert len(x) == config.nx == 800 and s.gamma == 5 / 3
    assert torch.equal(s.masses, centered.state.masses)
    assert torch.equal(s.fixed, centered.state.fixed)
    for tail, spacing in ((x[:12], config.dx), (x[-12:], 5 * config.dx)):
        torch.testing.assert_close(tail.diff(), x.new_full((11,), spacing), rtol=0, atol=1e-15)
    ratio = s.densities[1:-1] * (x[2:] - x[:-2]) / (2 * s.masses[1:-1])
    assert (ratio - 1).abs().max().item() == pytest.approx(0.02897618636, abs=1e-10)



@pytest.mark.parametrize(('figure', 'densityRight', 'fieldRight', 'end'), [
    (2, 0.125, -1., 0.49935225292235),
    (3, 0.2, 0., 0.49800087946434),
])
def test_pm04_full_right_spacing_width_retains_centered_placement(figure, densityRight, fieldRight, end):
    from pm04_spacing import brioWuPM04Wide, switchOnPM04Wide

    base, wide = {2: (brioWuPM04, brioWuPM04Wide), 3: (switchOnPM04, switchOnPM04Wide)}[figure]
    original, originalConfig = base()
    trial, config = wide()
    s = trial.state
    x = s.positions[:, 0]
    assert config.nx == originalConfig.nx == len(x)
    assert config.dx == originalConfig.dx and s.gamma == original.state.gamma
    assert x[-1].item() == pytest.approx(end, abs=2e-13)
    assert torch.equal(s.masses, original.state.masses) and torch.equal(s.fixed, original.state.fixed)
    assert torch.equal(x[:2], original.state.positions[:2, 0])
    centeredMass = s.densities[1:-1] * (x[2:] - x[:-2]) / 2
    torch.testing.assert_close(centeredMass, s.masses[1:-1], rtol=0, atol=4e-16)
    assert x[-2] + 2 * config.dx / s.densities[-1] > 0.5

    def smoothedState(s, width):
        coordinates = s.positions[:, 0]
        near = coordinates.abs() < 4 * width
        t = (coordinates[near] / width).exp()
        leftThermal = 1 / (s.gamma - 1)
        rightThermal = 0.1 / ((s.gamma - 1) * densityRight)
        torch.testing.assert_close(s.densities[near], (1 + densityRight * t) / (1 + t))
        torch.testing.assert_close(s.magneticField[near, 1], (1 + fieldRight * t) / (1 + t))
        torch.testing.assert_close(thermalEnergy(s)[near], (leftThermal + rightThermal * t) / (1 + t))

    fullSpacing = config.dx / densityRight
    smoothedState(s, fullSpacing)
    smoothedState(original.state, fullSpacing / 2)
