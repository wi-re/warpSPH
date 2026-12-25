"""Particle-rate checks for the NDSPMHD v2.1 Brio–Wu reference."""
from dataclasses import replace

import pytest
import torch
from warpSPHCore import get_torch_precision

from warpSPH.modules.spmhd.nd21 import nd21Rates
from warpSPH.modules.spmhd.nd21_density import nd21Pairs
from warpSPH.sample.nd21 import brioWuND21
from warpSPH.schemes.experimental.nd21 import initializeND21
from warpSPH.systems.nd21 import ND21State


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
