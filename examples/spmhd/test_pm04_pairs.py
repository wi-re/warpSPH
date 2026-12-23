"""Independent unequal-support pair checks for the Paper I equations."""
import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from warpSPHCore import KernelFunctions, SupportScheme, buildVerletList, get_torch_precision

from warpSPH.modules.spmhd.pm04 import pm04Pairs
from warpSPH.systems.pm04 import GAMMA, K_MIN, MU, PM04State
from warpSPH.utils.domain import buildDomainDescription


def cubic(distance, support):
    """Independent Eq. (23), with radial derivative in physical units."""
    h = support / 2
    q = distance / h
    if q < 1:
        shape = 1 - 1.5 * q**2 + 0.75 * q**3
        derivative = -3 * q + 2.25 * q**2
    elif q < 2:
        shape = 0.25 * (2 - q)**3
        derivative = -0.75 * (2 - q)**2
    else:
        shape = derivative = 0.
    return (2 * shape / (3 * h), 2 * derivative / (3 * h**2))


def setupPair(motion):
    wp.init()
    dtype = get_torch_precision()
    x = torch.tensor([[-0.16], [0.16]], dtype=dtype)
    rho = x.new_tensor([1.5, 0.5])
    mass = x.new_tensor([0.1, 0.1])
    # The distance is outside the left support but inside the right support.
    support = 3 * mass / rho
    if motion == 'approaching':
        front = (0.3, -0.24)
    elif motion == 'separating':
        front = (-0.3, 0.24)
    else:
        front = (0.1, 0.1)
    v = x.new_tensor([[front[0], 0.45, 0.22], [front[1], -0.32, 0.19]])
    b = x.new_tensor([[0.75, 0.6, -0.14], [0.75, -0.4, 0.25]])
    u = x.new_tensor([1.2, 0.7])
    energy = u + 0.5 * v.square().sum(1) + b.square().sum(1) / (2 * MU * rho)
    ids = torch.arange(2, dtype=torch.int32)
    state = PM04State(positions=x, velocities=v, supports=support, masses=mass, densities=rho,
                      kinds=torch.zeros_like(ids), materials=torch.zeros_like(ids), UIDs=ids, UIDcounter=2,
                      specificTotalEnergies=energy, magneticField=b,
                      dissipation=x.new_tensor([0.18, 0.08]), fixed=torch.zeros(2, dtype=torch.bool))
    domain = buildDomainDescription(1., 1, False, 'cpu', dtype)
    config = SimpleNamespace(dim=1, kernel=KernelFunctions.CubicSpline, domain=domain)
    adjacent = buildVerletList(state, domain, 1., SupportScheme.SuperSymmetric)
    return state, config, adjacent, u


def referencePair(state, u, i):
    j = 1 - i
    distance = float(state.positions[i, 0] - state.positions[j, 0])
    direction = math.copysign(1., distance)
    si, sj = float(state.supports[i]), float(state.supports[j])
    wi, gradi = cubic(abs(distance), si)
    wj, gradj = cubic(abs(distance), sj)
    raw = float(state.masses[j]) * (gradi + gradj) / 2
    gradient = direction * raw
    rho = state.densities
    bi, bj = state.magneticField[i], state.magneticField[j]
    vi, vj = state.velocities[i], state.velocities[j]
    p = (GAMMA - 1) * rho * u
    unit = vi.new_tensor([1., 0., 0.])
    stress = lambda b, P, d: (b[0] * b / MU - (P + b.dot(b) / (2 * MU)) * unit) / d**2
    siVec, sjVec = stress(bi, p[i], rho[i]), stress(bj, p[j], rho[j])
    dv = gradient * (siVec + sjVec)
    de = gradient * (vi.dot(sjVec) + vj.dot(siVec))
    drho = gradient * (vi[0] - vj[0])
    db = gradient / rho[i] * ((vj - vi) * bi[0] - bi * (vj[0] - vi[0]))
    referenceW = (cubic(si / 3, si)[0] + cubic(sj / 3, sj)[0]) / 2
    ratio = (wi + wj) / (2 * referenceW)
    stressCorrection = -0.8 / (2 * MU) * ratio**5
    tensile = gradient * stressCorrection * ((bi[0] / rho[i])**2 + (bj[0] / rho[j])**2)
    tensileWork = vi[0] * tensile
    dv = dv + tensile * unit
    de = de + tensileWork

    # Eq. (47) in its two-root published form, independent of the quadratic
    # fast speed implemented by the stage.
    def fast(index):
        sound = math.sqrt(float(GAMMA * p[index] / rho[index]))
        b = state.magneticField[index]
        va2 = float(b.dot(b) / (MU * rho[index]))
        cross = 2 * sound * float(b[0]) / math.sqrt(float(MU * rho[index]))
        return 0.5 * (math.sqrt(sound**2 + va2 + cross) + math.sqrt(sound**2 + va2 - cross))

    deltaV = vi - vj
    longitudinal = direction * float(deltaV[0])
    signal = fast(i) + fast(j) - longitudinal
    cfl = (fast(i) + fast(j) + abs(longitudinal)) / ((si + sj) / 4)
    thermal = p[i] * drho / rho[i]**2
    if longitudinal < 0:
        rhoMean = (rho[i] + rho[j]) / 2
        w = raw * signal * state.dissipation.mean() / rhoMean
        vhat = deltaV / deltaV.norm()
        transverseI = bi - (bi @ unit) * unit
        transverseJ = bj - (bj @ unit) * unit
        deltaB = transverseI - transverseJ
        energy = ((vi @ vhat).square() - (vj @ vhat).square()) / 2 + u[i] - u[j]
        energy += (transverseI.square().sum() - transverseJ.square().sum()) / (2 * MU * rhoMean)
        dv = dv + w * deltaV
        de = de + w * energy
        db = db + w * deltaB * rho[i] / rhoMean
        thermal += w * (u[i] - u[j] - deltaV.square().sum() / 2 - deltaB.square().sum() / (2 * MU * rhoMean))
    dk = math.log(4) / math.log(3) * max(float(drho / rho[i]), 0.)
    dk -= 0.1 * max(signal, 0.) / (si / 2) * (float(state.dissipation[i]) - K_MIN)
    return drho, dv, db, de, dk, cfl, tensileWork, thermal


@pytest.mark.parametrize('motion', ['approaching', 'separating', 'pure-shear'])
def test_pm04_pair_derivatives_and_work(motion):
    s, config, adjacent, u = setupPair(motion)
    got, source = pm04Pairs(s, config, adjacent, returnTensileWork=True)
    expected = tuple(zip(*(referencePair(s, u, i) for i in range(2)), strict=True))
    tol = 1e-11 if u.dtype == torch.float64 else 2e-5
    for observed, target in zip((*got, source), expected[:7], strict=True):
        torch.testing.assert_close(observed, torch.stack([torch.as_tensor(value, dtype=u.dtype)
                                                          for value in target]), atol=tol, rtol=tol)
    assert got.fieldRate[:, 0].abs().max() == 0.
    assert (s.masses[:, None] * got.acceleration).sum(dim=0).norm() < tol
    assert (s.masses * (got.totalEnergyRate - source)).sum().abs() < tol
    thermal = (got.totalEnergyRate - (s.velocities * got.acceleration).sum(1)
               - (s.magneticField * got.fieldRate).sum(1) / (MU * s.densities)
               + s.magneticField.square().sum(1) * got.densityRate / (2 * MU * s.densities.square()))
    torch.testing.assert_close(thermal, torch.stack(expected[-1]), atol=tol, rtol=tol)
    adiabatic = (GAMMA - 1) * u * got.densityRate / s.densities
    if motion == 'approaching':
        assert (s.masses * source).sum() < 0.
        assert (s.masses * (thermal - adiabatic) / u).sum() > 0
    else:
        torch.testing.assert_close(thermal, adiabatic, atol=tol, rtol=tol)


def test_pm04_courant_only_matches_full_kernel():
    s, config, adjacent, _ = setupPair('separating')
    full = pm04Pairs(s, config, adjacent)
    reduced = pm04Pairs(s, config, adjacent, courantOnly=True)
    assert torch.equal(full.maxSignalRate, reduced.maxSignalRate)
    for values in reduced[:-1]:
        assert torch.count_nonzero(values) == 0


def test_pm04_pair_directional_velocity_derivative():
    s, config, adjacent, u = setupPair('approaching')
    if u.dtype != torch.float64:
        pytest.skip('finite-difference gradient requires FP64')
    v0 = s.velocities
    direction = v0.new_tensor([[0.07, 0.19, -0.1], [-0.03, -0.08, 0.2]])

    def objective(scale):
        s.velocities = v0 + scale * direction
        rates = pm04Pairs(s, config, adjacent)
        return rates.acceleration[0].dot(direction[0]) + 0.2 * rates.totalEnergyRate[1]

    scale = u.new_tensor(0., requires_grad=True)
    derivative, = torch.autograd.grad(objective(scale), scale)
    eps = u.new_tensor(1e-6)
    central = (objective(eps) - objective(-eps)) / (2 * eps)
    torch.testing.assert_close(derivative, central, rtol=1e-5, atol=2e-8)
