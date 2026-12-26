"""Physical stage balances on the registered incident shock and stationary box."""
from fractions import Fraction
from functools import cache

import pytest
import torch
import warp as wp
from warpSPHCore._backend import BACKEND

from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase
from warpSPH.cases.compressibleWalls.shockReflection import shockReflectionCase
from warpSPH.rigidBody import BodyLoadChannel
from warpSPH.runner import CaseSpec, prepareContext

pytestmark = pytest.mark.skipif(BACKEND != 'warp', reason='The interval operators require Warp')


def _column(case, runtime, wall_representation='intervals', **overrides):
    params = dict(case.params, wallRepresentation=wall_representation)
    spec = CaseSpec(scheme='CRKSPH', params=params, **case.defaults)
    ctx = prepareContext(case, spec.merged(device=str(runtime.device), precision=runtime.precision,
                                          supportMode='KernelMeanSymmetric', **overrides))
    return ctx, case.buildSystem(ctx)


@pytest.mark.parametrize('case', [closedBoxCase, shockReflectionCase], ids=lambda case: case.name)
@pytest.mark.parametrize('wall_representation', ['intervals', 'reflected'])
def test_stationary_wall_force_and_power(case, runtime, wall_representation):
    ctx, system = _column(case, runtime, wall_representation)
    update, _, gas, boundary, loads = ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)
    assert boundary.status.item() == 0
    reaction = loads.bodies[:, BodyLoadChannel.pressure, 0]
    assert reaction[0] < 0 < reaction[1]
    # The right face is in uniform quiescent unit-pressure gas. The
    # homogeneous continuation has a measured initial density bias below 1%.
    assert reaction[1].item() == pytest.approx(case.params['p0'], rel=0.01)
    if case is shockReflectionCase:
        # A rarefaction on the left unloads state 2. The fixed face does
        # no mechanical work even though approaching/receding gas moves.
        from warpSPH.cases.compressibleWalls.shockReflection import reflectionStates
        assert -reaction[0] < reflectionStates(ctx)['p2']
        assert (gas.masses * update.dudt).abs().sum() > 0
    force = gas.masses * update.dvdt[:, 0]
    power = force * gas.velocities[:, 0] + gas.masses * update.dudt
    eps = torch.finfo(gas.masses.dtype).eps
    # A cancellation diagnostic over the whole column. Budget one
    # roundoff per row on the resolved two-wall load scale. The energy
    # rate also contains cancellation between kinetic and thermal work.
    budget = len(force) * eps * reaction.abs().sum()
    assert abs(force.sum() + reaction.sum()) <= budget
    assert abs(power.sum()) <= budget * gas.soundspeeds.max()


def test_reflected_box_preserves_the_discrete_rest_balance(runtime):
    sampled_ctx, sampled_system = _column(closedBoxCase, runtime, 'sampled')
    _, _, sampled = sampled_ctx.stepFunction(
        sampled_system, sampled_ctx.config.dt, sampled_ctx.config, sampled_ctx.schemeConfig
    )
    ctx, system = _column(closedBoxCase, runtime, 'reflected')
    update, _, gas, boundary, loads = ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)
    assert boundary.status.item() == 0
    rho0, p0 = ctx.param('rho0'), ctx.param('p0')
    # Maple 98 and 103 give the B7 lattice count S at H/dx=4 and the
    # outward residual (1-S)/3 on each of the three rows at either face.
    count = 1 - 2**-21
    expected_force = torch.zeros_like(gas.masses)
    expected_force[:3] = -p0 * (1 - count) / 3
    expected_force[-3:] = p0 * (1 - count) / 3
    # The input lattice is stored in box-length units. Budget its coordinate
    # rounding in units of one spacing, plus arithmetic in the short stencil.
    budget = 4 * ctx.spec.nx * torch.finfo(gas.masses.dtype).eps
    fluid = sampled.kinds == 0
    torch.testing.assert_close(gas.positions, sampled.positions[fluid], atol=0, rtol=0)
    # On the undisturbed lattice the registered sampled wall fills the same
    # support. Its own stage supplies an independent control for the retained
    # radius, including the shared Owen table approximation.
    torch.testing.assert_close(gas.supports, sampled.supports[fluid], atol=0, rtol=budget)
    torch.testing.assert_close(gas.densities, torch.full_like(gas.densities, rho0 * count),
                               atol=rho0 * budget, rtol=0)
    reaction = loads.bodies[:, BodyLoadChannel.pressure, 0]
    torch.testing.assert_close(reaction, reaction.new_tensor([-p0 * count, p0 * count]),
                               atol=p0 * budget, rtol=0)
    torch.testing.assert_close(gas.masses * update.dvdt[:, 0], expected_force,
                               atol=p0 * budget, rtol=0)


def _reflected_density_and_rate(gas, rows, speeds=(0, 0), *, scheme='CRKSPH'):
    """Evaluate maple/105_crk_reflected_rate.mpl's fixed-basis sums exactly.

    Use the binary inputs of this stage, including its current supports.
    Enumerate the physical images directly instead of using the solver's CSR.
    """
    x, h, m, v = [
        list(map(Fraction, field.tolist()))
        for field in (gas.positions[:, 0], gas.supports, gas.masses, gas.velocities[:, 0])
    ]
    donors = [(j, pos, v[j]) for j, pos in enumerate(x)]
    for pose, body, speed in zip(gas.bodyPoses, gas.rigidBodies, speeds, strict=True):
        endpoints = pose + wp.to_torch(body.discretization.points)[0, :, 0]
        face, outer = map(Fraction, endpoints.tolist())
        lo, hi = sorted((face, outer))
        donors.extend((j, 2 * face - pos, 2 * Fraction(speed) - v[j]) for j, pos in enumerate(x) if lo <= 2 * face - pos <= hi)

    knots = ((1, 1), (Fraction(5, 7), -7), (Fraction(3, 7), 21), (Fraction(1, 7), -35))

    def kernel(d, radius):
        q = abs(d) / radius
        if q >= 1:
            return 0, 0
        scale = Fraction(823543, 92160) / radius
        panels = [(knot - q, coefficient) for knot, coefficient in knots if q < knot]
        w = scale * sum(coefficient * t**6 for t, coefficient in panels)
        dw = scale * (6 * ((d > 0) - (d < 0)) / radius) * sum(
            coefficient * t**5 for t, coefficient in panels
        )
        return w, dw

    @cache
    def volume(i):
        return 1 / sum(kernel(pos - x[i], h[i])[0] for _, pos, _ in donors)

    def reference(i):
        if scheme != 'CRKSPH':
            # CompSPH gathers density. Monaghan and GSPH use the kernel
            # mean in this test. All three use the mean gradient, with
            # the query density cancelling out of -rho_i div(v).
            rho = rate = Fraction(0)
            for j, pos, velocity in donors:
                wi, di = kernel(pos - x[i], h[i])
                wj, dj = kernel(pos - x[i], h[j])
                rho += m[j] * (wi if scheme == 'CompSPH' else (wi + wj) / 2)
                rate -= m[j] * (velocity - v[i]) * (di + dj) / 2
            return float(rho), float(rate)
        stencil = []
        for j, pos, velocity in donors:
            d = pos - x[i]
            w, dw = kernel(d, h[j])
            if w:
                vol = volume(j)
                stencil.append((d, w * vol, dw * vol, m[j], vol, velocity))
        a, b, c = [sum(w * d**k for d, w, *_ in stencil) for k in range(3)]
        da, db, dc = [sum(dw * d**k for d, _, dw, *_ in stencil) for k in range(3)]

        # Differentiate the fixed-donor moment system M c = (1,t)
        # at query displacement t=0, then evaluate each scatter weight.
        def solve(f0, f1):
            return (c * f0 - b * f1) / (a * c - b * b), (a * f1 - b * f0) / (a * c - b * b)

        c0, c1 = solve(1, 0)
        dc0, dc1 = solve(-da * c0 - db * c1, 1 - db * c0 - dc * c1)
        weights = [(w * (c0 + c1 * d), mass, vol) for d, w, _, mass, vol, _ in stencil]
        rho = sum(w * mass for w, mass, _ in weights) / sum(w * vol for w, _, vol in weights)
        velocity_gradient = sum(
            (dw * (c0 + c1 * d) + w * (dc0 + dc1 * d)) * (velocity - v[i])
            for d, w, dw, _, _, velocity in stencil
        )
        return float(rho), float(-rho * velocity_gradient)

    return zip(*(reference(i) for i in rows))


def test_reflected_shock_density_and_rate(runtime):
    ctx, system = _column(shockReflectionCase, runtime, 'reflected')
    # By the fourth midpoint some images reach the query at the donor
    # radius while lying outside the query's own support.
    for _ in range(4):
        step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                       config=ctx.config, schemeConfig=ctx.schemeConfig)
        assert step.step_status.successful
        system = step.state
        ctx.config.dt = shockReflectionCase.timestep(ctx, system)
    _, gas, boundary, _ = step.stages[-1].aux
    update = step.stages[-1].update
    assert boundary.status.item() == 0
    # At the left face, receding gas deforms the sampled geometry and the
    # density rate produced by the fixed wall's reflected velocity is resolved.
    rows = slice(0, 5)
    density, rate = _reflected_density_and_rate(gas, range(rows.stop))
    assert rate[0] / density[0] < -0.25 * gas.soundspeeds[0].item() / ctx.config.dx
    eps = torch.finfo(gas.masses.dtype).eps
    torch.testing.assert_close(gas.densities[rows], gas.densities.new_tensor(density), rtol=16 * eps, atol=0)
    rate_scale = gas.soundspeeds[rows].max().item() * max(density) / ctx.config.dx
    torch.testing.assert_close(update.drhodt[rows], update.drhodt.new_tensor(rate),
                               rtol=96 * eps, atol=96 * eps * rate_scale)


def test_periodic_column_has_no_isolated_half_kernel(runtime):
    ctx, system = _column(closedBoxCase, runtime, periodic=True)
    with pytest.raises(NotImplementedError, match='nonperiodic'):
        ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)


@pytest.mark.parametrize("speed", [1.0, -1.0], ids=["push", "withdraw"])
@pytest.mark.parametrize("scheme", ["CRKSPH", "CompSPH", "Monaghan", "GSPH"])
def test_reflected_piston_wave_and_work(runtime, speed, scheme):
    """Registered piston at its configured resolution, with an impulsive start."""
    from warpSPH.cases.compressibleWalls.piston import pistonCase

    spec = CaseSpec(scheme=scheme, params=dict(pistonCase.params, wallRepresentation='reflected',
                                                 pistonSpeed=speed), **pistonCase.defaults)
    ctx = prepareContext(pistonCase, spec.merged(device=str(runtime.device), precision=runtime.precision,
                                                supportMode='KernelMeanSymmetric'))
    system = pistonCase.buildSystem(ctx)
    # The runner stores the end time at clock precision after initialization.
    # The physical face must still bound the original gas lattice.
    ctx.spec.tLimit = float(torch.tensor(ctx.spec.tLimit, dtype=system.state.positions.dtype))
    assert pistonCase.diagnostics(ctx, system)['penetrating'] == 0
    eps = torch.finfo(system.state.positions.dtype).eps
    # Maple 107. The empty lattice behind the withdrawing piston includes
    # its full 0.6 travel plus four cells. The other endpoint stays fixed.
    start = -0.92 if speed > 0 else -0.30
    pressure = 2.92664852060673 if speed > 0 else 0.273586141714808
    elapsed = 0.0
    for index in range(3):
        before = system.state
        dt = float(ctx.config.dt)
        step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                       config=ctx.config, schemeConfig=ctx.schemeConfig)
        assert step.step_status.successful
        if index == 0:
            first = step.stages[0]
            load = first.aux[-1].bodies[:, BodyLoadChannel.pressure, 0]
            # The O(dx) stencil resolves gas coordinates stored in length
            # units. Allow coordinate rounding in units of a lattice spacing.
            lattice_tol = 4 * ctx.spec.nx * eps
            assert -load[0].item() == pytest.approx(pressure, rel=lattice_tol)
            assert load[1].item() == pytest.approx(1 - 2**-21, rel=lattice_tol)
            # The Owen table shifts H slightly away from ideal 4 dx.
            # Evaluate the Maple 105 basis at the actual binary radii.
            rho, rate = _reflected_density_and_rate(first.aux[1], [0], (speed, 0), scheme=scheme)
            assert first.aux[1].densities[0].item() == pytest.approx(rho[0], rel=96 * eps)
            assert speed * rate[0] > 0.5 / ctx.config.dx
            assert first.update.drhodt[0].item() == pytest.approx(rate[0], rel=96 * eps)
            assert first.update.dEdt.sum().item() == pytest.approx(speed * pressure, rel=lattice_tol)

        if scheme != 'CRKSPH':
            # The midpoint predictor has unequal donor radii after the
            # impulsive start, distinguishing gather from the kernel mean.
            mid = step.stages[-1].aux[1]
            rho, rate = _reflected_density_and_rate(mid, [0], (speed, 0), scheme=scheme)
            assert mid.densities[0].item() == pytest.approx(rho[0], rel=96 * eps)
            assert step.stages[-1].update.drhodt[0].item() == pytest.approx(rate[0], rel=96 * eps)
        _, _, boundary, loads = step.stages[-1].aux
        assert boundary.status.item() == 0
        faces = wp.to_torch(boundary.groups['intervals'].world_points)[:, 0, 0]
        assert faces.tolist() == pytest.approx([start + speed * (elapsed + dt / 2), 0.92], abs=8 * eps)
        elapsed += dt
        system = step.state
        gas = system.state
        # The left centre lies half a layer stack outside its face.
        assert gas.bodyPoses[:, 0].tolist() == pytest.approx([start - 0.04 + speed * elapsed, 0.96], abs=8 * eps)
        assert gas.bodyVelocities[:, 0].tolist() == [speed, 0.0]
        reaction = loads.bodies[:, BodyLoadChannel.pressure, 0].double()
        # Subtract per row before reducing. The gas starts to move, so
        # the kinetic term and gas-pair work matter for every accepted step.
        mass = gas.masses.double()
        v, old = gas.velocities[:, 0].double(), before.velocities[:, 0].double()
        thermal = gas.internalEnergies.double() - before.internalEnergies.double()
        change = (mass * (thermal + 0.5 * (v - old) * (v + old))).sum()
        work = -dt * speed * reaction[0]
        assert work.item() * speed > 0
        budget = 4 * eps * (mass * before.internalEnergies.double()).sum()
        if scheme in ('Monaghan', 'GSPH'):
            # These schemes advance both u and E with explicit midpoint.
            # ΔK uses the mean endpoint velocity, whereas the thermal RHS
            # subtracts kinetic work at the predictor velocity. Keep that
            # finite-step difference separate from the wall work balance.
            predicted = step.stages[1].aux[1].velocities[:, 0].double()
            kinetic_difference = (mass * (v - old) * ((v + old)/2 - predicted)).sum()
            total_change = (gas.totalEnergies.double() - before.totalEnergies.double()).sum()
            assert abs(total_change - work) <= budget
            assert abs(change - work - kinetic_difference) <= budget
        else:
            assert abs(change - work) <= budget
        impulse = (mass * (v - old)).sum()
        assert abs(impulse + dt * reaction.sum()) <= 64 * eps * dt * reaction.abs().sum()
        ctx.config.dt = pistonCase.timestep(ctx, system)
