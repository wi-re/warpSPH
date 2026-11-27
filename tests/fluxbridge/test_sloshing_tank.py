"""Rolling hydrostatic wall action and the registered sloshing sensor."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPH.cases.freeSurface.sloshingTank import (
    _applyRollGravity, _DEFAULT_ROLL_FILE, loadRollHistory, sloshingTankCase,
)
from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.runner import getCase, run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPHBoundaries.validation.execution import ResidentExecution
from warpSPHBoundaries.validation.power5 import scalar_oracle
from warpSPHCore import KernelFunctions
from warpSPHCore.type_config import get_torch_precision


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('precision,budget', [('float32', 1e-5), ('float64', 1e-10)])
def test_live_roll_pressure_matches_cartesian_oracle(device, precision, budget):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    wp.init()
    device = torch.device(device)
    dtype = getattr(torch, precision)

    def data(value):
        return torch.tensor(value, dtype=dtype, device=device)

    h = .125
    state = SimpleNamespace(positions=data([[.03125, .0625], [.5, .75], [.25, .25]]),
                            supports=data([h]*3))
    config = SimpleNamespace(dx=.03125, kernel=KernelFunctions.Wendland2, domain=SimpleNamespace(
        min=data([-.25, -.25]), max=data([.75, 1.25]), periodic=torch.tensor([False, False], device=device)))
    sc = SimpleNamespace(fluxbridgeDomain=(data([0., 0.]), data([.5625, 1.])),
        fluxbridgeOffset=0., fluxbridgeCellCapacity=512,
        fluid=SimpleNamespace(restDensity=1., fixedSoundSpeed=20.),
        gravityConfig=SimpleNamespace(active=True, type=GravityType.Directional,
                                     direction=data([0., -1.]), magnitude=9.81),
        diffusionParams=SimpleNamespace(inviscid=True, inviscidAlpha=.02),
        surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=np.pi/3))
    params = dict(rollStartTime=0.)
    roll = loadRollHistory(_DEFAULT_ROLL_FILE)
    ctx = SimpleNamespace(schemeConfig=sc, scratch={'rollHistory': roll},
                          device=device, dtype=dtype, param=lambda k: params[k])
    wall = resolveFluxBridgeWall(state, config, sc)
    pairs, work = wall.batch.pairs, wall.batch.work_storage
    direction = sc.gravityConfig.direction
    pressure, switch, rho = data([.11, .001, .17]), data([1., 0., 1.]), data([1.02, 1.03, .99])

    def rect(lo, hi):
        return [lo, (hi[0], lo[1]), hi, (lo[0], hi[1])]

    # Corner union (disjoint rectangles), right face, and a query with no solid support.
    parts = [[rect((-1., -1.), (-.25, 1.)), rect((-.25, -1.), (1., -.5))],
             [rect((.5, -1.), (1., 1.))], []]
    requests = wall.evaluator.requests[1:7]
    moments = np.array([
        [sum(scalar_oracle(poly, (0., 0.), 160, kernel='w2', profile=req.profile, alpha=req.alpha,
                           derivative=req.derivative) for poly in row) * h**req.scale
         for req in requests] for row in parts])
    gradients, weighted = moments[:, :2], moments[:, 2:].reshape((3, 2, 2))
    inputs = [control.double().cpu().numpy() for control in (pressure, switch, rho)]

    observed_clamp = False
    for active, t in [(True, .4), (True, 1.4), (False, 1.4)]:
        _applyRollGravity(ctx, t)
        assert sc.gravityConfig.direction is direction
        sc.gravityConfig.active = active
        theta = np.interp(t, roll['t'], roll['theta'])
        g = np.array([-np.sin(theta), -np.cos(theta)], dtype=precision).astype(float)*9.81*active
        for clamp in (False, True):
            p, s, r = inputs
            affine = g @ weighted
            if clamp:
                q = (affine*gradients).sum(axis=1) / np.maximum((gradients**2).sum(axis=1), (1e-5/h)**2)
                removed = np.where(q < 0, np.minimum(q+p, 0), 0)
                observed_clamp |= (removed < -.01).any()
                affine -= removed[:, None]*gradients
            expected = -((p+s*p)[:, None]*gradients + affine)/r[:, None]
            with ResidentExecution(str(device), allocations=True, precision=precision):
                force = wall.pressure(pressure, switch, rho, clamp=clamp)
            np.testing.assert_allclose(force.cpu(), expected, rtol=budget, atol=budget*np.max(abs(expected)))
    assert observed_clamp
    wall.batch.check()
    assert wall.batch.pairs is pairs and wall.batch.work_storage is work


def test_registered_fluxbridge_sloshing_roll_and_sensor():
    case = getCase('sloshingTank')
    assert case is sloshingTankCase
    dtype = get_torch_precision()
    spec = CaseSpec(scheme=case.scheme, params={**case.params, 'wallRepresentation': 'fluxbridge',
                                               'rollStartTime': .4}).merged(**case.defaults).merged(
        nx=96, nSteps=16, kernel='Wendland2', cudaGraph=False, execution='eager', device='cpu',
        precision=str(dtype).removeprefix('torch.'), plot=False, store=False, show=False, video=False, progress=False, quiet=True)
    result = run(case, spec)
    assert not result.diverged and len(result.trajectory) == 17
    state = result.state.state
    assert state.positions.dtype == dtype
    assert (state.kinds == 0).all()
    sensor = torch.tensor(case.params['sensorPos'], dtype=state.positions.dtype)
    r = torch.linalg.vector_norm(state.positions-sensor, dim=1)
    radius = case.params['probeRadius']
    w = torch.exp(-4*r[r < radius]**2/radius**2)
    assert len(w) >= 3
    physical_p = case.params['rho0Physical']*case.params['soundSpeed']**2/7 * (state.densities[r < radius]**7-1)
    expected = float((physical_p*w).sum()/w.sum())
    assert abs(expected) > .01
    final = result.trajectory[-1]
    assert final['sensorPressure'] == pytest.approx(expected, rel=1e-10 if dtype == torch.float64 else 1e-5)
    assert final['sensorPressureProbe'] == final['sensorPressure']
    assert final['rollAngleDeg'] > result.trajectory[0]['rollAngleDeg'] > 3.
