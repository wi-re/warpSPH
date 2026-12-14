"""A stationary bed has zero material velocity throughout a midpoint step."""
from dataclasses import replace

import torch


def test_stationary_free_slip_bed_continuity_matches_material_motion(runtime):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPH.runner import run

    def initial(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        state.velocities[state.kinds == 0] = state.velocities.new_tensor([0.4, -0.2])

    def configure(ctx):
        dambreakCase.configureScheme(ctx)
        ctx.schemeConfig.diffusionParams.inviscid = True
        ctx.schemeConfig.diffusionParams.inviscidAlpha = 0.0
        ctx.schemeConfig.diffusionParams.densityDelta = 0.0
        ctx.schemeConfig.mdbcNoPenShiftMode = 'off'
        ctx.schemeConfig.shiftProperties.active = False

    case = replace(dambreakCase, initialConditions=initial, configureScheme=configure)

    def step(kind):
        result = run(case, scheme='deltaSPH', integrationScheme='symplecticEuler',
                     device='cpu', nx=32, nSteps=1, adaptiveDt=False, cudaGraph=False,
                     quiet=True, progress=False, plot=False, video=False,
                     params=dict(wallBC=kind, targetDt=1e-4))
        assert result.nSteps == 1
        state = result.state.state
        return state.densities[state.kinds == 0]

    # With viscosity off, both samplings of the stationary bed impose the
    # same material velocity in continuity. The incoming flow compresses.
    stationary = step('constant')
    free_slip = step('freeSlip')
    assert (stationary.max() - stationary.min()) / stationary.mean() > 1e-6
    torch.testing.assert_close(free_slip, stationary, rtol=0, atol=0)
