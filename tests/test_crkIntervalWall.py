"""Physical stage balances on the registered incident shock and stationary box."""
import pytest
import torch
from warpSPHCore._backend import BACKEND

from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase
from warpSPH.cases.compressibleWalls.shockReflection import shockReflectionCase
from warpSPH.rigidBody import BodyLoadChannel
from warpSPH.runner import CaseSpec, prepareContext

pytestmark = pytest.mark.skipif(BACKEND != 'warp', reason='The interval operators require Warp')


def _column(case, runtime, **overrides):
    params = dict(case.params, wallRepresentation='intervals')
    spec = CaseSpec(scheme='CRKSPH', params=params, **case.defaults)
    ctx = prepareContext(case, spec.merged(device=str(runtime.device), precision=runtime.precision,
                                          supportMode='KernelMeanSymmetric', **overrides))
    return ctx, case.buildSystem(ctx)


@pytest.mark.parametrize('case', [closedBoxCase, shockReflectionCase], ids=lambda case: case.name)
def test_stationary_wall_force_and_power(case, runtime):
    ctx, system = _column(case, runtime)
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


def test_periodic_column_has_no_isolated_half_kernel(runtime):
    ctx, system = _column(closedBoxCase, runtime, periodic=True)
    with pytest.raises(NotImplementedError, match='nonperiodic'):
        ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)
