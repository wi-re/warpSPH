"""Particle-rate checks for the NDSPMHD v2.1 1D shock references."""
from dataclasses import replace

import pytest
import torch
from warpSPHCore import get_torch_precision

from warpSPH.modules.spmhd.nd21 import nd21Rates
from warpSPH.modules.spmhd.nd21_density import nd21Pairs
from warpSPH.sample.nd21 import brioWuND21, shockND21
from warpSPH.schemes.experimental.nd21 import initializeND21
from warpSPH.systems.nd21 import ND21State, nd21Config


requiresFP64 = pytest.mark.skipif(get_torch_precision() != torch.float64, reason='v2.1 requires FP64 Core')


@pytest.mark.skipif(get_torch_precision() == torch.float64, reason='exercises the FP32 build guard')
def test_nd21_rejects_wrong_core_precision_before_neighbor_search():
    with pytest.raises(ValueError, match='warpSPHCore_PRECISION=float64'):
        brioWuND21()


def fp64(values):
    return torch.tensor(values, dtype=torch.float64)


@requiresFP64
def test_nd21_initial_rates_match_the_pinned_executable():
    state, config = brioWuND21()
    result = initializeND21(state, config)
    rates = result.rates
    # Three adjacent transition rows from the v2.1 gfortran FP64 initial
    # derivative trace, prior to the step of zero duration.
    selected = slice(713, 716)
    expected = {
        'dvx': [-511.12118250655067, 3232.211495112006, 580.3973341540257],
        'dvy': [-128.2845156771034, -1992.0154687578506, 356.20030058284186],
        'dby': [-157.35788515800505, -179.306776833983, 105.81938460277755],
        'den': [150.90762247505586, 250.28077971332772, 486.33496778496624],
    }
    for name, target in expected.items():
        torch.testing.assert_close(getattr(rates, name)[selected], fp64(target), rtol=1e-13, atol=3e-12)
    for name in ('dbx', 'dalpha', 'drho', 'dh'):
        assert not getattr(rates, name).any()
    torch.testing.assert_close(torch.stack((rates.dtCourant, rates.dtForce, rates.dtAV)),
                               fp64([0.0003141893626324798, 0.000567167163976586, 0.00031418936263247975]),
                               rtol=1e-13, atol=0.)


@requiresFP64
def test_nd21_pair_dissipation_momentum_entropy_and_stress_work():
    state = ND21State(x=fp64([-0.2, 0.15]), m=fp64([0.15, 0.22]), rho=fp64([1.35, 0.6]),
                      h=fp64([0.14, 0.24]), vx=fp64([0.4, -0.25]), vy=fp64([0.25, -0.13]),
                      bx=fp64([0.75, 0.75]), by=fp64([0.5, -0.4]), en=fp64([1.1, 0.8]),
                      alpha=fp64([0.22, 0.25]), omega=fp64([0.98, 1.12]))
    pairs = nd21Pairs(state.x, state.h, numReal=2)
    assert pairs.activeI.tolist() == [False, True]
    entropy = []
    for motion in (state, replace(state, vx=-state.vx)):
        rate = nd21Rates(motion, pairs)
        mass = motion.m
        torch.testing.assert_close(mass @ rate.dvx, fp64(0.), rtol=0., atol=1e-14)
        torch.testing.assert_close(mass @ rate.dvy, fp64(0.), rtol=0., atol=1e-14)
        torch.testing.assert_close(rate.dh, -(motion.h / motion.rho) * rate.drho)
        torch.testing.assert_close(rate.dbx, fp64([0., 0.]), rtol=0., atol=3e-15)

        adiabatic = motion.p / motion.rho.square() * rate.drho
        entropy.append(mass @ ((rate.den - adiabatic) / motion.en))
        field2 = motion.bx.square() + motion.by.square()
        specificEnergyRate = (rate.den + motion.vx * rate.dvx + motion.vy * rate.dvy
                              + (motion.bx * rate.dbx + motion.by * rate.dby) / motion.rho
                              - 0.5 * field2 / motion.rho.square() * rate.drho)
        # The symmetric stress offset carries net kinetic work, without a
        # corresponding term in the release's thermal-energy equation.
        radial = pairs.gradWi / motion.omega
        stress = max(0.75, float((0.5 * field2 - motion.p).max()))
        stressWork = -mass.prod() * stress * (radial / motion.rho.square()).sum()
        stressWork *= (motion.vx[0] - motion.vx[1]) * pairs.dx[0].sign()
        torch.testing.assert_close(mass @ specificEnergyRate, stressWork, rtol=0., atol=2e-14)
        torch.testing.assert_close(rate.dtForce, (motion.h / torch.hypot(rate.dvx, rate.dvy)).min().sqrt(),
                                   rtol=2e-15, atol=0.)

    assert entropy[0] > entropy[1] > 0.
    assert nd21Rates(state, pairs).dalpha[1] > 0.
    assert (nd21Rates(replace(state, vx=-state.vx), pairs).dalpha < 0.).all()


@requiresFP64
@pytest.mark.parametrize(('case', 'imagforce', 'transition', 'expected', 'limits'), [
    ('mshk3', 2, 503, {
        'dvx': [-121.28695017063467, 96.32777123610927, -12.923946140817407],
        'dvz': [-6.365182298672538, -6.103779626517511, 3.349303593011541],
        'dbz': [116.88619423734247, 119.70940161711661, 10.701822946430621],
        'den': [391.52060951750184, 412.3712230396922, 36.09451296118757],
        'dalphaB': [63.85319381032422, 68.64874943526574, 4.964644742080167],
    }, [0.0006014415241854274, 0.0038645528003208554, 0.0006014415241854274]),
    ('mshk3', 5, 503, {
        'dvx': [-126.20375941996744, 91.61288347400867, -10.336763855657182],
        'dvy': [18.15947314494985, 18.44560492408759, 1.323288964120796],
        'dvz': [0., 0., 0.],
        'dalphaB': [63.85319381032422, 68.64874943526574, 4.964644742080167],
    }, [0.0006014415241854274, 0.0037749771494622873, 0.0006014415241854274]),
    ('mshk7', 2, 265, {
        'dvx': [-2701.1188484502964, 6218.3302518560995, 499.96223808987355],
        'dbx': [-2606.4201074039365, -2606.420107403937, -209.55973348490505],
        'den': [70122.14668672353, 57946.786143455705, 4659.000682980624],
        'dalphaB': [0., 0., 0.],
        'dh': [-11.087422851821326, -11.08742285182133, -0.8914439277313646],
    }, [0.00024861227923685954, 0.0009814224267950828, 0.00024861227923685954]),
])
def test_nd21_inflow_initial_rates_match_the_pinned_executable(case, imagforce, transition, expected, limits):
    # Three transition rows from the FP64 diagnostic executable's startup
    # trace. In mshk7 the dbx column differentiates the native Bx/rho.
    config = replace(nd21Config(case), imagforce=imagforce)
    result = initializeND21(*shockND21(case, config))
    rates = result.rates
    selected = slice(transition, transition + 3)
    for name, target in expected.items():
        torch.testing.assert_close(getattr(rates, name)[selected], fp64(target), rtol=2e-13, atol=4e-12)
    torch.testing.assert_close(torch.stack((rates.dtCourant, rates.dtForce, rates.dtAV)),
                               fp64(limits), rtol=2e-13, atol=0.)


@requiresFP64
@pytest.mark.parametrize('normalJump', [0., 0.25])
def test_nd21_resistivity_switch_uses_the_larger_current_or_divergence(normalJump):
    config = nd21Config('mshk3')
    state = ND21State(x=fp64([-0.2, 0.15]), m=fp64([0.15, 0.22]), rho=fp64([1.35, 0.6]),
                      h=fp64([0.14, 0.24]), vx=fp64([0., 0.]), vy=fp64([0., 0.]),
                      bx=fp64([0.75, 0.75 + normalJump]), by=fp64([0.5, -0.4]),
                      bz=fp64([-0.4, 0.02]), en=fp64([1.1, 0.8]),
                      alpha=fp64([0.22, 0.25]), omega=fp64([0.98, 1.12]), alphaB=fp64([0.3, 0.4]))
    pairs = nd21Pairs(state.x, state.h, numReal=2)
    rates = nd21Rates(state, pairs, config=config)
    radial = 0.5 * (pairs.gradWi / state.omega + pairs.gradWj / state.omega.flip(0))
    currentJump = torch.hypot(state.by.diff(), state.bz.diff())
    source = torch.maximum(currentJump, fp64(10 * normalJump))
    source = source * radial.abs() * state.m.flip(0) / state.rho.pow(1.5)
    field2 = state.bx.square() + state.by.square() + state.bz.square()
    wave2 = config.gamma * (config.gamma - 1) * state.en + field2 / state.rho
    decay = 0.1 * wave2.sqrt() / state.h
    expected = (2 - state.alphaB) * source - state.alphaB * decay
    torch.testing.assert_close(rates.dalphaB, expected, rtol=2e-14, atol=2e-14)

    fixed = replace(state, fixed=torch.tensor([True, False]))
    wallRates = nd21Rates(fixed, pairs, config=config)
    assert wallRates.dalphaB[0].item() == 0.
    torch.testing.assert_close(wallRates.dalphaB[1], rates.dalphaB[1], rtol=0., atol=0.)
    torch.testing.assert_close(wallRates.dtCourant, rates.dtCourant, rtol=0., atol=0.)
    force = (rates.dvx[1].square() + rates.dvy[1].square() + rates.dvz[1].square()).sqrt()
    torch.testing.assert_close(wallRates.dtForce, (state.h[1] / force).sqrt(), rtol=2e-15, atol=0.)


@requiresFP64
def test_nd21_toth_direct_field_control_changes_only_native_induction():
    specific = nd21Config('mshk7')
    direct = replace(specific, imhd=11)
    specificState, _ = shockND21('mshk7', specific)
    directState, _ = shockND21('mshk7', direct)
    for nativeField, directField in zip(specificState.magneticField(specific), directState.magneticField(direct), strict=True):
        torch.testing.assert_close(nativeField, directField, rtol=5e-16, atol=0.)

    specificStart = initializeND21(specificState, specific)
    directStart = initializeND21(directState, direct)
    qRates, bRates = specificStart.rates, directStart.rates
    state = specificStart.state
    for field in ('x', 'vx', 'rho', 'h', 'en', 'alpha', 'alphaB'):
        assert torch.equal(getattr(state, field), getattr(directStart.state, field))
    for field in ('dvx', 'dvy', 'dvz', 'den', 'dalpha', 'dalphaB', 'drho', 'dh', 'dtCourant', 'dtForce', 'dtAV'):
        torch.testing.assert_close(getattr(qRates, field), getattr(bRates, field), rtol=3e-15, atol=4e-12)
    for field in ('bx', 'by', 'bz'):
        qRate = getattr(qRates, 'd' + field)
        expected = state.rho * qRate + getattr(state, field) * qRates.drho
        torch.testing.assert_close(getattr(bRates, 'd' + field), expected, rtol=3e-15, atol=4e-12)
    assert qRates.dby.abs().max() < 1e-11
    assert bRates.dby.max() > 2000.


@requiresFP64
@pytest.mark.parametrize('fieldJump', [(0., 0., 0.), (0., 0.2, -0.15), (0.1, 0.2, -0.15)])
def test_nd21_morris_pair_preserves_isotropic_balance_with_correct_difference_force(fieldJump):
    config = nd21Config('mshk3')
    field = fp64([0.56, 0.3, -0.4]) + fp64([(0., 0., 0.), fieldJump])
    state = ND21State(x=fp64([-0.2, 0.15]), m=fp64([0.15, 0.22]), rho=fp64([1.35, 0.6]),
                      h=fp64([0.14, 0.24]), vx=fp64([0., 0.]), vy=fp64([0.24, 0.12]),
                      vz=fp64([-0.13, 0.17]), bx=field[:, 0], by=field[:, 1], bz=field[:, 2],
                      en=fp64([1.1, 0.8]), alpha=fp64([0.22, 0.25]), omega=fp64([0.98, 1.12]),
                      alphaB=fp64([0.3, 0.4]))
    pairs = nd21Pairs(state.x, state.h, numReal=2)
    assert pairs.activeI.tolist() == [False, True]
    baseline = nd21Rates(state, pairs, config=config)
    morris = nd21Rates(state, pairs, config=replace(config, imagforce=5))
    acceleration = torch.stack((morris.dvx, morris.dvy, morris.dvz), dim=1)

    # Eqs. (25)–(26), Price & Monaghan (2005), with the release's individual
    # pressure gradients and its mean corrected gradient on the tensor jump.
    corrected = pairs.gradWi / state.omega
    normal = pairs.dx.sign()
    anisotropicStress = field * state.bx[:, None]
    gradient = corrected.mean() * normal / state.rho.prod()
    tensorDifference = (anisotropicStress.flip(0) - anisotropicStress) * gradient[:, None]
    totalPressure = state.pressure(config) + 0.5 * field.square().sum(dim=1)
    isotropic = corrected @ (totalPressure / state.rho.square())
    isotropicForce = -isotropic * normal[:, None] * fp64([1., 0., 0.])
    expected = state.m.flip(0)[:, None] * (isotropicForce + tensorDifference)
    torch.testing.assert_close(acceleration, expected, rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(state.m @ acceleration, 2 * state.m.prod() * tensorDifference[0],
                               rtol=2e-14, atol=2e-14)
    if fieldJump[0] == 0:
        torch.testing.assert_close(state.m @ morris.dvx, fp64(0.), rtol=0., atol=2e-14)
    if fieldJump == (0., 0., 0.):
        assert not acceleration[:, 1:].any()
    else:
        assert (state.m @ acceleration[:, 1:]).norm().item() > 1e-3

    for name in ('dbx', 'dby', 'dbz', 'den', 'dalpha', 'dalphaB', 'drho', 'dh', 'dtCourant', 'dtAV'):
        assert torch.equal(getattr(baseline, name), getattr(morris, name))
    forceLimit = (state.h / acceleration.norm(dim=1)).min().sqrt()
    torch.testing.assert_close(morris.dtForce, forceLimit, rtol=2e-14, atol=0.)
