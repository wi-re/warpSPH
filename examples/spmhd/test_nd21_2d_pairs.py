"""Independent pair checks for the NDSPMHD v2.1 planar rate operator."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch
from warpSPHCore import get_torch_precision

from warpSPH.modules.spmhd.nd21_2d import nd21Divergences2D, nd21Rates2D
from warpSPH.sample.nd21_2d import sampleND21
from warpSPH.schemes.experimental.nd21_2d import initializeND21
from warpSPH.systems.nd21_2d import ND21State2D, nd21Config2D


def fp64(values):
    return torch.tensor(values, dtype=torch.float64)


def makePair(config):
    x = fp64([[0.12, 0.2], [0.21, 0.32]])
    v = fp64([[0.25, 0.30, -0.39], [0.05, 0.13, 0.36]])
    b = fp64([[0.85, 0.10, 0.25], [0.35, 0.70, -0.21]])
    rho = fp64([1.30, 0.65])
    if config.imhd == 1:
        b = b / rho[:, None]
    state = ND21State2D(x, v, b, fp64([0.15, 0.22]), rho, fp64([0.14, 0.24]),
                        fp64([0.67, 0.31]), fp64([0.12, 0.27]), fp64([0.98, 1.12]), fp64([0.08, -0.17]))
    i, j = torch.tensor([0, 1]), torch.tensor([1, 0])
    dx = x[i] - x[j]
    grad = fp64([-2.3, -1.2])
    pairs = SimpleNamespace(i=i, j=j, dx=dx, distance=dx.norm(dim=1), gradWi=grad, gradWj=grad.flip(0))
    return state, pairs


def referencePair(state, pairs, config):
    """One interaction computed as gas, Maxwell, tensile and dissipative terms."""
    physical = state.magneticField(config)
    pressure = state.pressure(config)
    reciprocal = 1 / state.rho
    rho2 = state.rho.square()
    grad = pairs.gradWi / state.omega
    normal = torch.cat((pairs.dx[0] / pairs.distance[0], fp64([0.])))
    dotB = physical @ normal
    fieldJump = physical[0] - physical[1]
    velocityJump = state.v[0] - state.v[1]
    dnormal = float(velocityJump @ normal)
    radial = grad.mean()
    rhoMeanInverse = reciprocal.mean()
    alpha = state.alpha.mean()
    fast = []
    for i in range(2):
        # The published two-root expression for magnetosonic speed.
        sound = math.sqrt(float(config.gamma * pressure[i] / state.rho[i]))
        speed2 = sound**2 + float(physical[i].square().sum() * reciprocal[i])
        cross = 2. * sound * float(dotB[i]) * math.sqrt(float(reciprocal[i]))
        fast.append(0.5 * (math.sqrt(speed2 + cross) + math.sqrt(speed2 - cross)))
    vsig = 0.5 * max(sum(fast) - config.beta * dnormal, 0.)
    resistiveSpeed = 0.5 * sum(fast) + abs(dnormal)
    conductSpeed = torch.sqrt((pressure[0] - pressure[1]).abs() * rhoMeanInverse)
    courantSpeed = max(vsig, 0.5 * (sum(fast) + config.beta * abs(dnormal)), resistiveSpeed)
    pressureStress = -((pressure + 0.5 * physical.square().sum(dim=1)) * grad / rho2).sum() * normal
    magneticStress = (physical * (dotB * grad / rho2)[:, None]).sum(dim=0)
    forcedDiv = (dotB * grad / rho2).sum()
    viscous = alpha * vsig * radial * rhoMeanInverse * min(dnormal, 0.)
    antisymmetric = pressureStress + magneticStress + viscous * normal
    dv = torch.stack((state.m[1] * (antisymmetric - physical[0] * forcedDiv),
                      state.m[0] * (-antisymmetric + physical[1] * forcedDiv)))

    densityNormal = pairs.dx[0] / (pairs.distance[0] + torch.finfo(state.rho.dtype).eps)
    drho = state.m.flip(0) * (velocityJump[:2] @ densityNormal) * grad
    divB = -state.m.flip(0) * (fieldJump @ normal) * radial * reciprocal
    correctedField = -state.m.flip(0)[:, None] * (dotB * grad / state.rho)[:, None] * velocityJump
    diffusion = config.alphaBMin * resistiveSpeed * radial * rhoMeanInverse.square()
    correctedField = correctedField + ((state.rho * state.m.flip(0))[:, None]
                                        * diffusion * torch.stack((fieldJump, -fieldJump)))
    db = (correctedField / state.rho[:, None] if config.imhd == 1 else
          correctedField + physical * (drho * reciprocal)[:, None])

    irreversible = (-0.5 * alpha * vsig * min(dnormal, 0.)**2 * radial * rhoMeanInverse
                    - 0.5 * diffusion * fieldJump.square().sum())
    exchange = config.alphaUMin * conductSpeed * radial * rhoMeanInverse * (state.en[0] - state.en[1])
    den = pressure / rho2 * drho + state.m.flip(0) * (irreversible + exchange * fp64([1., -1.]))
    decay = config.avdecayconst / state.h * (config.gamma * pressure * reciprocal
                                           + physical.square().sum(dim=1) * reciprocal).sqrt()
    factor = math.log(4.) / math.log((config.gamma + 1.) / (config.gamma - 1.))
    dalpha = (config.alphaMin - state.alpha) * decay + factor * (2 - state.alpha) * (drho * reciprocal).clamp_min(0.)
    dtCourant = state.h.min() / courantSpeed
    dtForce = (state.h / dv.norm(dim=1)).min().sqrt()
    dtAV = state.h.min() / (max(float(alpha), config.alphaUMin, config.alphaBMin) * vsig)

    return dict(dv=dv, db=db, den=den, dalpha=dalpha, drho=drho, dh=-state.h * drho / (2 * state.rho),
                dtCourant=dtCourant, dtForce=dtForce, dtAV=dtAV, divB=divB), forcedDiv, courantSpeed


@pytest.mark.parametrize('case', ['mstable', 'morstang'])
def test_nd21_2d_matches_independent_force_induction_and_dissipation(case):
    config = nd21Config2D(case)
    state, pairs = makePair(config)
    rates = nd21Rates2D(state, pairs, config=config)
    expected, forcedDiv, _ = referencePair(state, pairs, config)
    for name, target in expected.items():
        torch.testing.assert_close(getattr(rates, name), target, rtol=2e-14, atol=2e-14)
    fieldI, fieldJ = state.magneticField(config)
    tensileDefect = state.m.prod() * (fieldJ - fieldI) * forcedDiv
    torch.testing.assert_close(state.m @ rates.dv, tensileDefect, rtol=2e-14, atol=2e-14)
    assert rates.dv[:, 2].abs().max() > 0.
    assert rates.db[:, 2].abs().max() > 0.
    assert not rates.gradPsi.any() and not rates.dpsi.any()
    assert rates.dtClean is None


@pytest.mark.parametrize('case', ['mstable', 'morstang'])
def test_nd21_2d_release_cleaning_updates_only_the_scalar_and_diagnostic_gradient(case):
    config = nd21Config2D(case)
    state, pairs = makePair(config)
    base = nd21Rates2D(state, pairs, config=config)
    native = nd21Rates2D(state, pairs, config=replace(config, idivbzero=2))
    reference, _, courantSpeed = referencePair(state, pairs, config)
    expectedPsi = -courantSpeed**2 * reference['divB'] - config.psidecayfact * state.psi * courantSpeed / state.h
    torch.testing.assert_close(native.dpsi, expectedPsi, rtol=2e-14, atol=2e-14)
    assert native.gradPsi[:, :2].abs().max() > 0.
    assert not native.gradPsi[:, 2].any()
    for key in reference:
        assert torch.equal(getattr(base, key), getattr(native, key))


@pytest.mark.parametrize('sigma', [0., 0.3])
@pytest.mark.parametrize('case', ['mstable', 'morstang'])
def test_nd21_2d_constrained_cleaning_is_conjugate_and_dissipates(sigma, case):
    config = nd21Config2D(case)
    state, pairs = makePair(config)
    base = nd21Rates2D(state, pairs, config=config)
    active = nd21Rates2D(state, pairs, config=replace(config, cleanSigma=sigma))

    physical = state.magneticField(config)
    fieldDifference = physical - physical.flip(0)
    normal = pairs.dx / pairs.distance[:, None]
    gradient = pairs.gradWi / state.omega
    div = -state.m.flip(0) / state.rho * (fieldDifference[:, :2] * normal).sum(dim=1) * gradient
    speed = ((config.gamma * state.pressure(config) + physical.square().sum(dim=1)) / state.rho).sqrt()
    decay = sigma * speed / state.h
    phi = state.psi
    torch.testing.assert_close(active.cleaningDivB, div, rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(active.dpsi, -speed * div + (0.5 * base.drho / state.rho - decay) * phi)

    fieldRate = active.db - base.db
    torch.testing.assert_close(fieldRate, active.gradPsi, rtol=2e-14, atol=2e-14)
    if config.imhd == 1:
        fieldRate = fieldRate * state.rho[:, None]
    magneticPower = (physical * fieldRate).sum(dim=1) / state.rho
    scalarPower = phi * active.dpsi / state.rho - 0.5 * phi.square() * base.drho / state.rho.square()
    dampingPower = state.m @ (phi.square() * decay / state.rho)
    torch.testing.assert_close(state.m @ (magneticPower + scalarPower), -dampingPower,
                               rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(active.cleaningDamping, dampingPower)
    torch.testing.assert_close(active.cleaningEnergy, 0.5 * state.m @ (phi.square() / state.rho))
    torch.testing.assert_close(active.dtClean, (state.h / speed).min())
    assert torch.equal(base.divB, active.divB)
    assert torch.equal(base.den, active.den)
    assert torch.equal(base.dv, active.dv)


@pytest.mark.parametrize('case', ['mstable', 'morstang'])
def test_nd21_2d_accepted_divergence_diagnostics_use_their_matched_stencils(case):
    config = nd21Config2D(case)
    state, pairs = makePair(config)
    rates = nd21Rates2D(state, pairs, config=replace(config, cleanSigma=0.3))
    values = nd21Divergences2D(state, pairs, config)
    _, symmetricPair, _ = referencePair(state, pairs, config)
    expectedSymmetric = state.rho * state.m.flip(0) * symmetricPair * fp64([1., -1.])
    torch.testing.assert_close(values.release, rates.divB, rtol=0., atol=0.)
    torch.testing.assert_close(values.difference, rates.cleaningDivB, rtol=0., atol=0.)
    torch.testing.assert_close(values.symmetric, expectedSymmetric, rtol=2e-14, atol=2e-14)
    assert not torch.allclose(values.release, values.difference)

    field = fp64([[0.5, 0.75, 0.625], [0.5, 0.75, 0.625]])
    uniformNative = field / state.rho[:, None] if config.imhd == 1 else field
    constant = nd21Divergences2D(replace(state, b=uniformNative), pairs, config)
    torch.testing.assert_close(constant.release, fp64([0., 0.]), rtol=0., atol=1e-15)
    torch.testing.assert_close(constant.difference, fp64([0., 0.]), rtol=0., atol=1e-15)
    assert constant.symmetric.abs().min() > 0.


@pytest.mark.skipif(get_torch_precision() != torch.float64, reason='Core search requires FP64')
@pytest.mark.parametrize(('case', 'rows', 'dv', 'db', 'limits'), [
    ('mstable', [0, 1000, 1800],
     [[-0.30856444938339056, 0.5346572510320675, -0.04046602790147362],
      [-0.021691263072952882, 0.0357735739075733, 0.6173922791889463],
      [-0.20231142361980714, 0.35304354041216435, -0.46517607000778394]],
     [[-0.30869613957783504, 0.5346773978470833, -0.04046602790153064],
      [-0.020233013951590013, 0.03504460815426626, 0.6173922791889462],
      [-0.20397423226321273, 0.3532937337133514, -0.46517607000778444]],
     [0.036746059717123324, 0.2550605724986911, 0.36746544214893123]),
    ('morstang', [0, 133, 511],
     [[-1.1735120561107824, -0.6308062280419673, 0.], [-0.5544158504344636, 2.8403023457750987, 0.],
      [-0.33124842154051937, -0.20256667807379672, 0.]],
     [[-0.3398315091828737, -0.18465059517025384, 0.], [0.1848896639149475, 0.16399094745478043, 0.],
      [0.3431102770764422, 0.15710924364457085, 0.]],
     [0.025529410815546563, 0.08865181189154044, 0.025529410815546563]),
])
def test_nd21_2d_independent_initial_rates_match_fortran(case, rows, dv, db, limits):
    # Actual v2.1 FP64 startup rows from mstable and the declared ot32 control.
    config = nd21Config2D(case)
    if case == 'morstang':
        config = replace(config, psep=1./32, endTime=0.5)
    result = initializeND21(*sampleND21(case, config))
    rates = result.rates
    torch.testing.assert_close(rates.dv[rows], fp64(dv), rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(rates.db[rows], fp64(db), rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(torch.stack((rates.dtCourant, rates.dtForce, rates.dtAV)),
                               fp64(limits), rtol=2e-13, atol=0.)
