import torch

from warpSPH.caseUtils import build_sdfs
from warpSPH.cases.freeSurface.dambreak import dambreakCase, prepareRegions
from warpSPH.configurations import BCType, RegionType
from warpSPH.runner import CaseSpec
from warpSPH.runner.runner import prepareContext


def test_dambreak_samples_the_anchored_column_and_configured_wall():
    case = dambreakCase
    params = dict(case.params, W=4.0, fillRatio=0.4, fluidWidth=0.36,
                  obstacleActive=False, wallBC='freeSlip')
    spec = CaseSpec(caseName=case.name).merged(**case.defaults).merged(
        device='cpu', nx=20, L=2.0, params=params)
    ctx = prepareContext(case, spec)

    wall, column = prepareRegions(ctx)
    args = ctx.scratch['args']
    centered, fluid_sdf, wall_sdf, obstacle_sdf = build_sdfs(
        ctx.config, ctx.schemeConfig, args.band, args, ctx.config.domain,
        ctx.scratch['interiorDomain'], ctx.scratch['obstacle'])
    centered_fluid, centered_wall = centered

    assert (wall.type, column.type) == (RegionType.Boundary, RegionType.Fluid)
    assert (centered_fluid.type, centered_wall.type) == (RegionType.Fluid, RegionType.Boundary)
    assert wall.kind is BCType.freeSlip
    assert centered_wall.kind is BCType.noSlip
    assert column.particles.positions.numel() > 0
    assert column.particles.positions[:, 0].max() < 0
    assert centered_fluid.particles.positions[:, 0].max() > 0

    query = torch.tensor([[-1.5, -0.6], [0.5, -0.6]], dtype=ctx.dtype)
    assert (column.sdf(query)[0] < 0).tolist() == [True, False]
    assert (centered_fluid.sdf(query)[0] < 0).tolist() == [True, True]
    torch.testing.assert_close(wall.sdf(query), wall_sdf(query), rtol=0, atol=0)
    assert fluid_sdf(query)[0].shape == (2,)
    assert obstacle_sdf is None
