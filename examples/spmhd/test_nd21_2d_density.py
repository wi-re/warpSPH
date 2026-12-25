"""Static checks of the released periodic 2D particle and density setup."""

from dataclasses import replace
import math

import pytest
import torch
from warpSPHCore import get_torch_precision

from warpSPH.modules.spmhd.nd21_2d_density import nd21Density2D, nd21Kernel2D, nd21Pairs2D
from warpSPH.sample.nd21_2d import sampleND21
from warpSPH.systems.nd21_2d import SETUP_PI, WAVE_DIRECTION, nd21Config2D


pytestmark = pytest.mark.skipif(get_torch_precision() != torch.float64, reason='NDSPMHD v2.1 uses FP64')


def _kernel(q2, ikernel):
    """Independent scalar power-sum representation at the two q² bins."""
    pi = 3.141592653589
    limit = 4. if ikernel == 0 else 9.
    step = limit / 4000
    base = min(int(q2 / step), 4000)

    def values(index):
        q = math.sqrt(index * step)
        a, b, c = (max(radius - q, 0.) for radius in (1., 2., 3.))
        if ikernel == 0:
            norm = (10. / (7. * pi)) / 4.
            return norm * (b**3 - 4. * a**3), -3 * norm * (b*b - 4. * a*a)
        norm = 7. / (478. * pi)
        return norm * (c**5 - 6. * b**5 + 15. * a**5), -5 * norm * (c**4 - 6. * b**4 + 15. * a**4)

    lo, hi = values(base), values(min(base + 1, 4000))
    return tuple(a + (b - a) * (q2 - base * step) / step for a, b in zip(lo, hi, strict=True))


@pytest.mark.parametrize('ikernel', [0, 3])
def test_continuous_kernel_quantities_interpolate_in_fp64_q_squared(ikernel):
    q2 = torch.tensor([0., 0.37235485, 0.999999, 1.405123456, 3.999999, 8.878235, 9.01], dtype=torch.float64)
    expect = torch.tensor([_kernel(float(q), ikernel) for q in q2], dtype=q2.dtype)
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        values = torch.column_stack(nd21Kernel2D(q2, ikernel))
    finally:
        torch.set_default_dtype(default)
    torch.testing.assert_close(values, expect, rtol=0., atol=6e-16)


def test_unequal_periodic_pair_supports_cover_corner_images():
    config = nd21Config2D('morstang')
    x = torch.tensor([[-.48, -.48], [.48, -.48], [-.48, .48], [.48, .48], [0., 0.]], dtype=torch.float64)
    h = x.new_tensor([.035, .01, .01, .01, .02])
    pairs = nd21Pairs2D(x, h, config)
    rows = dict(zip(zip(pairs.i.tolist(), pairs.j.tolist()), range(pairs.i.numel()), strict=True))
    assert set(rows) == {(0, j) for j in [1, 2, 3]} | {(j, 0) for j in [1, 2, 3]}
    corner, reverse = rows[0, 3], rows[3, 0]
    torch.testing.assert_close(pairs.dx[corner], x.new_tensor([.04, .04]), rtol=0., atol=1e-15)
    torch.testing.assert_close(pairs.dx[reverse], -pairs.dx[corner])
    assert pairs.activeI[corner] and not pairs.activeJ[corner]
    assert pairs.gradWi[corner] < 0. and pairs.gradWj[corner] == 0.


def test_alfven_filled_hexagonal_lattice_and_native_field():
    s, c = sampleND21('mstable')
    assert s.x.shape == (32 * 64, 2)
    dx, dy = c.xmax[0] / 32, c.xmax[1] / 64
    assert s.x[0].tolist() == pytest.approx([dx / 4, dy / 6])
    assert s.x[32].tolist() == pytest.approx([3 * dx / 4, dy / 6 + dy])
    assert s.m.unique().item() == pytest.approx(dx * dy)
    unit = s.v.new_tensor((*WAVE_DIRECTION, 0.))
    torch.testing.assert_close(s.magneticField(c), s.v + unit, rtol=0., atol=3e-16)
    torch.testing.assert_close(s.v.norm(dim=1), torch.full_like(s.rho, .1), rtol=0., atol=5e-17)


def test_orszag_tang_quadrant_order_and_velocity_signs():
    s, c = sampleND21('morstang', replace(nd21Config2D('morstang'), psep=1 / 32))
    assert s.x.shape == (32**2, 2)
    assert s.x[0].tolist() == [-.5 + c.psep / 2] * 2
    assert torch.equal(s.x[0, 1], s.x[256, 1]) and torch.equal(s.x[0, 0], -s.x[256, 0])
    assert torch.equal(s.x[0, 0], s.x[512, 0]) and torch.equal(s.x[0, 1], -s.x[512, 1])
    assert torch.equal(s.v[0], s.v[768] * s.v.new_tensor([-1., -1., 1.]))
    expected = -math.sin(2. * SETUP_PI * (float(s.x[0, 1]) + .5))
    assert float(s.v[0, 0]) == pytest.approx(expected)
    assert bool((s.psi == 0.).all())


def test_density_and_gradh_after_several_newton_sweeps():
    cfg = replace(nd21Config2D(), psep=2 * nd21Config2D().psep)
    s, cfg = sampleND21('mstable', cfg)
    v = s.v.clone()
    v[:, :2] = 0.2 * s.x
    entry = replace(s, h=1.15 * s.h, v=v)
    got = nd21Density2D(entry, cfg)
    assert got.iterations > 1
    s = got.state
    i = len(s.x) // 2 + 3
    hi, xi = float(s.h[i]), s.x[i]
    length = xi.new_tensor(cfg.xmax) - xi.new_tensor(cfg.xmin)
    dx = xi - s.x
    dx -= torch.round(dx / length) * length
    rho = dwdh = rate = 0.
    for j in range(len(s.x)):
        distance = float(dx[j].norm())
        w, grad = _kernel((distance / hi)**2, cfg.ikernel)
        w /= hi**2
        grad /= hi**3
        m = float(s.m[j])
        rho += m * w
        dwdh += m * (-distance * grad - 2 * w) / hi
        normal = float((s.v[i, :2] - s.v[j, :2]) @ dx[j]) / (distance + torch.finfo(s.x.dtype).eps)
        rate += m * normal * grad
    omega = 1. + hi * dwdh / (2 * rho)
    assert float(s.rho[i]) == pytest.approx(rho, abs=2e-14)
    assert float(s.omega[i]) == pytest.approx(omega, abs=2e-14)
    assert float(got.drho[i]) == pytest.approx(rate / omega, abs=2e-14)
    assert float(got.dh[i]) == pytest.approx(-hi * rate / (2 * rho * omega), abs=2e-14)


def test_native_psi_reset_is_limited_to_partial_density_rows():
    config = replace(nd21Config2D('morstang'), psep=1 / 16, idivbzero=2)
    state, config = sampleND21('morstang', config)
    h = state.h.clone()
    h[11] *= 1.15
    trial = replace(state, h=h, psi=torch.ones_like(state.psi))
    native = nd21Density2D(trial, config)
    assert native.iterations > 1
    assert torch.where(native.state.psi == 0.)[0].tolist() == [11]
    constrained = nd21Density2D(trial, replace(config, idivbzero=0, cleanSigma=0.8))
    assert torch.equal(constrained.state.psi, trial.psi)
