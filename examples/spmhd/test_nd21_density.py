"""Static checks of the independently initialized v2.1 Brio–Wu tube."""

from dataclasses import replace
import math

import pytest
import torch
from warpSPHCore import get_torch_precision

from warpSPH.modules.spmhd.nd21_density import nd21Density, nd21Ghosts, nd21Kernel, nd21Pairs


pytestmark = pytest.mark.skipif(get_torch_precision() != torch.float64, reason='NDSPMHD v2.1 reference uses FP64')


def _cubicBin(index):
    norm = 0.66666666666
    q2 = index * 0.001
    q = math.sqrt(q2)
    if q < 1.:
        return norm * (1 - 1.5 * q2 + 0.75 * q * q2), norm * (-3 * q + 2.25 * q2)
    if q < 2.:
        return norm * 0.25 * (2 - q)**3, norm * (-0.75 * (2 - q)**2)
    return 0., 0.


def _tabulated(q2):
    low = min(int(q2 * 1000.), 4000)
    high = min(low + 1, 4000)
    delta = q2 - low * 0.001
    return tuple(a + (b - a) * 1000. * delta for a, b in zip(_cubicBin(low), _cubicBin(high)))


def test_table_interpolates_in_squared_distance_at_double_precision():
    q2 = torch.tensor([0., 0.696896895653861481, 1.405123456, 2.78758758261544592, 4., 4.01],
                      dtype=torch.float64)
    expected = torch.tensor([_tabulated(float(q)) for q in q2], dtype=q2.dtype)
    defaultDtype = torch.get_default_dtype()
    try:
        # Integer-bin coordinates must still use the q² dtype when the
        # ambient default is FP32.
        torch.set_default_dtype(torch.float32)
        weight, gradient = nd21Kernel(q2)
    finally:
        torch.set_default_dtype(defaultDtype)
    torch.testing.assert_close(torch.column_stack((weight, gradient)), expected, atol=2e-16, rtol=0.)


def test_pair_union_and_signs_with_unequal_supports():
    x = torch.tensor([0.0, 0.12, 0.24], dtype=torch.float64)
    h = torch.tensor([0.035, 0.078, 0.03], dtype=x.dtype)
    pairs = nd21Pairs(x, h)
    assert list(zip(pairs.i.tolist(), pairs.j.tolist())) == [(0, 1), (1, 0), (1, 2), (2, 1)]
    assert pairs.activeI.tolist() == [False, True, True, False]
    assert pairs.activeJ.tolist() == [True, False, False, True]
    torch.testing.assert_close(pairs.wi, pairs.wj[[1, 0, 3, 2]])
    assert bool((pairs.gradWi <= 0.).all())
    assert pairs.dx.tolist() == pytest.approx([-0.12, 0.12, -0.12, 0.12])


def test_sharp_setup_count_fill_and_reflections():
    from warpSPH.sample.nd21 import brioWuND21

    state, config = brioWuND21()
    assert int((state.x < 0).sum()) == 715
    assert int((state.x > 0).sum()) == 89
    leftDx, rightDx = -config.xmin / 715, config.xmax / 89
    assert state.x[0].item() == pytest.approx(config.xmin + 0.5 * leftDx)
    assert state.x[-1].item() == pytest.approx(config.xmax - 0.5 * rightDx)
    assert state.m.unique().item() == pytest.approx(leftDx)
    assert state.en.unique().tolist() == [0.8, 1.]
    assert state.by.unique().tolist() == [-1., 1.]
    extended, parents = nd21Ghosts(replace(state, vx=torch.linspace(-1., 2., 804, dtype=state.x.dtype)), config)
    assert parents.tolist() == [0, 1, 802, 803]
    reflectedWalls = state.x.new_tensor([config.xmin, config.xmin, config.xmax, config.xmax])
    torch.testing.assert_close(extended.x[-4:], 2 * reflectedWalls - state.x[parents])
    torch.testing.assert_close(extended.vx[-4:], -extended.vx[parents])
    torch.testing.assert_close(extended.by[-4:], state.by[parents])


def test_density_converges_to_reference_mass_sum_and_gradh():
    from warpSPH.sample.nd21 import brioWuND21

    state, config = brioWuND21()
    given = replace(state, vx=0.3 * state.x)
    solved = nd21Density(given, config)
    s, a = solved.state, solved.withGhosts
    assert solved.iterations == 1
    assert torch.equal(s.h, given.h)  # Accepted without another Newton update.
    for i in [0, 300, 714, 715, 716, 803]:
        rhoi = dwdhi = ratei = 0.
        xi, hi, vxi = float(s.x[i]), float(s.h[i]), float(s.vx[i])
        for j in range(a.x.numel()):
            dx = xi - float(a.x[j])
            r = abs(dx)
            w, dw = _tabulated((r / hi)**2)
            w, dw = w / hi, dw / hi**2
            mass = float(a.m[j])
            rhoi += mass * w
            dwdhi += mass * (-r * dw - w) / hi
            ratei += mass * (vxi - float(a.vx[j])) * dx / (r + torch.finfo(s.x.dtype).eps) * dw
        omega = 1 + hi * dwdhi / rhoi
        assert float(s.rho[i]) == pytest.approx(rhoi, abs=5e-14)
        assert float(s.omega[i]) == pytest.approx(omega, abs=5e-14)
        assert float(solved.drho[i]) == pytest.approx(ratei / omega, abs=5e-14)
        assert float(solved.dh[i]) == pytest.approx(-hi / rhoi * ratei / omega, abs=5e-14)


@pytest.mark.parametrize('case,count,leftCount,bounds,velocity,transverseB,alphaB,gamma', [
    ('mshk3', 821, 504, (-0.74891, 0.50891), (1.2, 0.), (1.015541, 1.128379), 0., 1.666667),
    ('mshk7', 532, 266, (-1.33, 1.33), (10., -10.), (1.410474, 1.410474), 0.75, 1.66666667),
])
def test_released_inflow_tubes_have_fixed_end_strips(case, count, leftCount, bounds, velocity, transverseB, alphaB, gamma):
    from warpSPH.sample.nd21 import shockND21

    s, config = shockND21(case)
    assert (config.xmin, config.xmax) == pytest.approx(bounds)
    assert config.gamma == gamma
    assert len(s.x) == count and int((s.x < 0).sum()) == leftCount
    assert s.fixed.sum().item() == 6
    assert s.fixedParent[s.fixed].tolist() == [3, 3, 3, count - 4, count - 4, count - 4]
    assert bool((s.fixedParent[~s.fixed] == -1).all())
    assert (s.vx[0].item(), s.vx[-1].item()) == velocity
    assert nd21Ghosts(s, config)[1].numel() == 0
    bx, by, bz = s.magneticField(config)
    assert (by[0].item(), by[-1].item()) == pytest.approx(transverseB, abs=1e-15)
    assert s.alphaB.unique().item() == alphaB
    if case == 'mshk3':
        assert (s.vz[0].item(), s.vz[-1].item()) == (0.5, 0.)
        assert bz.unique().item() == 0.5641896
        assert s.x[0].item() == pytest.approx(config.xmin + 0.5 * (-config.xmin / leftCount))
        assert s.x[-1].item() == pytest.approx(config.xmax - 0.5 * (config.xmax / (count - leftCount)))
    else:
        assert s.x[1].item() - s.x[0].item() == pytest.approx(config.psep)
        torch.testing.assert_close(bx, torch.full_like(bx, 1.410474), atol=3e-16, rtol=0.)
        torch.testing.assert_close(s.bx, torch.full_like(bx, 1.410474) / s.rho, atol=0., rtol=0.)
        assert abs(s.bx[0].item() - bx[0].item()) > 1e-3
        assert (s.en[0].item(), s.en[-1].item()) == pytest.approx((20 / (gamma - 1), 1 / (gamma - 1)))


def test_fixed_density_rows_mirror_parent_while_velocity_stays_held():
    from warpSPH.sample.nd21 import shockND21

    s, config = shockND21('mshk3')
    trial = replace(s, vx=0.3 * s.x, rho=torch.where(s.fixed, s.rho * 1.03, s.rho),
                    h=torch.where(s.fixed, s.h * 0.98, s.h),
                    omega=torch.where(s.fixed, s.omega * 1.05, s.omega))
    measured = nd21Density(trial, config)
    s = measured.state
    parents = s.fixedParent[s.fixed]
    for val in (s.rho, s.h, s.omega, measured.drho, measured.dh):
        torch.testing.assert_close(val[s.fixed], val[parents], atol=0., rtol=0.)
    assert measured.drho[parents].abs().min().item() > 0.
    assert torch.equal(s.vx, trial.vx)
    assert torch.equal(s.en, trial.en)
