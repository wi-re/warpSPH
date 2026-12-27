"""Signed piston work and the accepted pressure-energy state on the registered case."""
from fractions import Fraction

import pytest
import torch
import warp as wp
from warpSPHCore._backend import BACKEND

from warpSPH.cases.compressibleWalls.piston import pistonCase
from warpSPH.modules.pesph.initialization import initializePESPHState
from warpSPH.modules.timestep.pesph import pesphTimestep
from warpSPH.rigidBody import BodyLoadChannel
from warpSPH.runner import CaseSpec, prepareContext

pytestmark = pytest.mark.skipif(BACKEND != 'warp', reason='Reflected PESPH requires Warp')


def _piston_sums(gas, gamma, rows):
    """Exact evaluation of the independently derived Maple 105 B7 kernel.

    Use the represented gas state and place the two reflecting faces from the
    accepted body poses. Enumerate the real and image donors directly.
    """
    x, h, mass, speed, energy = [list(map(Fraction, field.tolist())) for field in (
        gas.positions[:, 0], gas.supports, gas.masses, gas.velocities[:, 0], gas.totalEnergies)]
    weights = [(Fraction(gamma) - 1) * (e - m*v*v/2)
               for e, m, v in zip(energy, mass, speed, strict=True)]
    donors = list(zip(x, mass, weights, strict=True))
    for pose, body in zip(gas.bodyPoses, gas.rigidBodies, strict=True):
        face, back = map(Fraction, (pose + wp.to_torch(body.discretization.points)[0, :, 0]).tolist())
        lo, hi = sorted((face, back))
        for pos, m, w in zip(x, mass, weights, strict=True):
            image = 2*face - pos
            if lo <= image <= hi:
                donors.append((image, m, w))

    knots = ((1, 1), (Fraction(5, 7), -7), (Fraction(3, 7), 21), (Fraction(1, 7), -35))
    expected = []
    for i in rows:
        n = rho = pressure = Fraction(0)
        for pos, m, w in donors:
            q = abs(x[i] - pos)/h[i]
            if q < 1:
                kernel = Fraction(823543, 92160)/h[i] * sum(c*(k - q)**6 for k, c in knots if q < k)
                n += kernel
                rho += m*kernel
                pressure += w*kernel
        expected.append((float(n), float(rho), float(pressure)))
    return gas.masses.new_tensor(expected).T


@pytest.mark.parametrize('speed', [1.0, -1.0], ids=['push', 'withdraw'])
def test_reflected_pesph_piston_work_and_accepted_closure(runtime, speed):
    params = dict(pistonCase.params, pistonSpeed=speed, wallRepresentation='reflected')
    spec = CaseSpec(scheme='PESPH', params=params, **pistonCase.defaults)
    ctx = prepareContext(pistonCase, spec.merged(device=str(runtime.device), precision=runtime.precision))
    system = pistonCase.buildSystem(ctx)
    initializePESPHState(system, ctx.config, ctx.schemeConfig)
    dt = pesphTimestep(ctx, system)
    initial = system.state
    initial_energy = initial.totalEnergies.double().clone()
    initial_velocity = initial.velocities[:, 0].double().clone()
    initial_poses = initial.bodyPoses.clone()

    step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=dt,
                                   config=ctx.config, schemeConfig=ctx.schemeConfig)
    first, midpoint = step.stages
    gas = step.state.state
    eps = torch.finfo(gas.masses.dtype).eps
    tol = max(ctx.schemeConfig.adaptiveSupportThreshold, 4 * ctx.spec.nx * eps)
    first_reaction = first.aux[-1].bodies[:, BodyLoadChannel.pressure, 0]
    # Maple 107's continuum shock and rarefaction loads from unit initial gas.
    # The lattice closure has a small initial density error, on the support
    # solve and represented spacing scales.
    first_pressure = 2.92664991614216 if speed > 0 else 0.273586272170909
    assert first_reaction.tolist() == pytest.approx([-first_pressure, 1.0], rel=4*tol)
    assert first.update.dEdt.double().sum().item() == pytest.approx(speed * first_pressure, rel=4*tol)

    reaction = midpoint.aux[-1].bodies[:, BodyLoadChannel.pressure, 0].double()
    assert reaction[0] < 0 < reaction[1]
    work = -dt * speed * reaction[0]
    assert work * speed > 0
    change = (gas.totalEnergies.double() - initial_energy).sum()
    assert abs(change - work) <= 4 * eps * initial_energy.abs().sum()
    impulse = (gas.masses.double() * (gas.velocities[:, 0].double() - initial_velocity)).sum()
    assert abs(impulse + dt * reaction.sum()) <= 64 * eps * dt * reaction.abs().sum()

    expected_poses = initial_poses[:, 0] + dt * initial_poses.new_tensor([speed, 0.0])
    torch.testing.assert_close(gas.bodyPoses[:, 0], expected_poses, atol=8*eps, rtol=0)
    rows = [0, 1, len(gas.masses)//2, len(gas.masses)-1]
    n, rho, pressure = _piston_sums(gas, ctx.schemeConfig.gamma, rows)
    ns = n * gas.supports[rows]
    torch.testing.assert_close(ns, torch.full_like(ns, ctx.config.targetNeighbors/2), atol=0, rtol=tol)
    torch.testing.assert_close(gas.densities[rows], rho, atol=0, rtol=96*eps)
    torch.testing.assert_close(gas.pressures[rows], pressure, atol=0, rtol=96*eps)
