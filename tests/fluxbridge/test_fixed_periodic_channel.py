"""Periodic fixed channel moments and physical actions across the authored cut."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore import KernelFunctions


@pytest.mark.parametrize("kernel,key", [
    (KernelFunctions.Wendland2, "w2"), (KernelFunctions.Wendland4, "w4"),
    (KernelFunctions.Wendland6, "w6"), (KernelFunctions.CubicSpline, "cubic"),
])
def test_periodic_morris_normalization_matches_discrete_shear(kernel, key):
    from warpSPH.modules.analyticBoundary.viscosityCalibration import morrisLatticeFactor
    from warpSPHBoundaries.edge.kernels import KERNELS, peval

    terms = []
    for x in range(-3, 4):
        for y in range(-3, 4):
            distance = math.hypot(x, y)/4
            if 0 < distance < 1:
                for lo, hi, coefficients in KERNELS[key].pieces:
                    if lo <= distance < hi:
                        derivative = tuple(i*c for i, c in enumerate(coefficients) if i)
                        gradient = float(peval(derivative, distance))/math.pi
                        terms.append(-gradient*distance*y*y/(4**4*(distance**2+.0025)))
                        break
    assert morrisLatticeFactor(kernel, 4) == pytest.approx(math.fsum(terms), abs=5e-13)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("precision,budget", [("float32", 1e-5), ("float64", 1e-10)])
@pytest.mark.parametrize("wall_bc", ["noSlip", "freeSlip"])
def test_michel_fixed_plate_characteristic(device, precision, budget, wall_bc):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    wp.init()

    def data(values):
        return torch.tensor(values, dtype=getattr(torch, precision), device=device)

    # The same lower plate at each side of the cut, the opposite upper plate,
    # empty support, exact support tangency, and a query inside the wall.
    y = [.09375, .09375, .40625, .25, .125, -.03125]
    h = .125
    edges = data([[[-.5, 0.], [.5, 0.]], [[.5, 0.], [.5, .5]],
                  [[.5, .5], [-.5, .5]], [[-.5, .5], [-.5, 0.]]])
    seams = torch.tensor([[1, 3]], dtype=torch.int32, device=device)
    geometry = Geometry.polygon(wp.from_torch(edges), solid="outside", periodic_seams=wp.from_torch(seams))
    state = SimpleNamespace(
        positions=data(list(zip([.015625, .984375, .984375, .015625, .984375, .015625], y))),
        velocities=data([[.6, .07], [.6, .07], [.6, -.07], [.6, .07], [.6, .07], [.6, .07]]),
        supports=data([h]*6), densities=data([1.]*6), masses=data([.03125**2]*6))
    config = SimpleNamespace(dx=.03125, kernel=KernelFunctions.Wendland2, domain=SimpleNamespace(
        min=data([0., -.3125]), max=data([1., .8125]),
        periodic=torch.tensor([True, False], device=device)))
    scheme = SimpleNamespace(fluxbridgeDomain=geometry, fluxbridgePeriodicOrigin=data([.5, 0.]),
        fluxbridgePairCapacity=24, fluxbridgeCellCapacity=512, fluxbridgeWallBC=wall_bc,
        fluid=SimpleNamespace(restDensity=1., fixedSoundSpeed=10.), wallViscosityClosure="alphaMirror",
        gravityConfig=SimpleNamespace(active=False, type=GravityType.Directional, direction=[0., -1.], magnitude=0.),
        diffusionParams=SimpleNamespace(inviscid=True, inviscidAlpha=.17, viscidNu=.017,
                                        viscousTerm=ViscosityTerm.monaghanGingold),
        surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3))
    wall = resolveFluxBridgeWall(state, config, scheme)
    initial = data([.02, .02, .02, .7, .2, .02])
    result = initial.clone()

    def expected_characteristic():
        ref = initial.cpu().numpy().astype(float).copy()
        for i, (height, velocity) in enumerate(zip(y, state.velocities.cpu().numpy().astype(float))):
            normal_sign = 1 if height <= .25 else -1
            distance = min(height, .5-height)
            support = float(state.supports[i])
            if distance >= support:
                continue
            vx, vy = velocity
            rel = np.array([0., -2*vy] if wall_bc == "freeSlip" else [-2*vx, -vy])
            speed = np.linalg.norm(rel)
            if distance <= 0:
                ref[i] = max(ref[i], speed)
            elif speed:
                # Extrema of the directional linear functional occur at a
                # clipped arc endpoint or an admissible stationary direction.
                boundary = -normal_sign*distance/support
                tangent = math.sqrt(1-boundary**2)
                directions = [np.array([tangent, boundary]), np.array([-tangent, boundary])]
                for direction in (rel/speed, -rel/speed):
                    if normal_sign*(direction[1]-boundary) <= 0:
                        directions.append(direction)
                ref[i] = max(ref[i], max(abs(rel@direction) for direction in directions))
        return ref

    # Independent differentiation of the half-plane integrals reduces to
    # their line traces in units of inverse length.
    abscissae, weights = np.polynomial.legendre.leggauss(64)

    def expected_gradient():
        out = np.zeros((len(y), 2))
        for i, (height, support) in enumerate(zip(y, state.supports.cpu().numpy().astype(float))):
            d = min(height, .5-height)
            if abs(d) >= support:
                continue
            chord = math.sqrt(support**2-d**2)
            norm = 7/(math.pi*support**2)
            q = np.hypot(chord*abscissae, d)/support
            kernel = norm*(1-q)**4*(1+4*q)
            q0 = .03125/(1.897367*support)
            w0 = norm*(1-q0)**4*(1+4*q0)
            sign = -1 if height <= .25 else 1
            out[i,1] = sign*chord*(weights @ (kernel + .2/5/w0**4*kernel**5))
        return out

    for scale in (1., -.625, 0.):
        state.velocities = state.velocities*scale
        if scale == 0.:
            state.supports[2] = .0625
        result.copy_(initial)
        actual = wall.characteristic(state, fluid=result)
        gradient = wall.shift(state, .2, volumeWeighted=True)
        assert actual is result
        np.testing.assert_allclose(result.cpu(), expected_characteristic(), rtol=budget, atol=budget*.02)
        torch.testing.assert_close(result[0], result[1], rtol=0., atol=0.)
        torch.testing.assert_close(result[3:5], initial[3:5], rtol=0., atol=0.)
        # The existing W and W⁵ gradient directs the negative Michel shift
        # into the fluid on either plate. Tangential residual uses the raw
        # physical magnitude, because the exact tangential component is zero.
        assert gradient[0,1] < 0
        assert gradient[2,1] >= 0
        reference_gradient = expected_gradient()
        np.testing.assert_allclose(gradient.cpu(), reference_gradient, rtol=budget,
                                   atol=budget*np.abs(reference_gradient).max())
        torch.testing.assert_close(gradient[0], gradient[1], rtol=budget, atol=0.)
        assert float(gradient[:,0].abs().max()) <= budget*float(gradient[:,1].abs().max())
        torch.testing.assert_close(gradient[3:5], data([[0., 0.]]*2), rtol=0., atol=0.)
    wall.batch.check()

    # A stale search is invalid, while rebuilding the same layout publishes
    # usable geometry independently of its generation.
    geometry.update_device(wp.from_torch(edges))
    wall.characteristic(state, fluid=result)
    assert torch.isnan(result).all()
    wall.search.rebuild_device()
    state.positions = state.positions.clone()
    state.velocities = data([[.6, .07]]*len(y))
    result.copy_(initial)
    wall.characteristic(state, fluid=result)
    np.testing.assert_allclose(result.cpu(), expected_characteristic(), rtol=budget, atol=budget*.02)


def test_periodic_channel_registered_michel_and_plate_load_defaults(monkeypatch):
    from warpSPH.cases.boundaries.periodicChannel import periodicChannelCase
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import FluxBridgeWall
    from warpSPH.runner import getCase, run
    from warpSPH.runner.caseSpec import CaseSpec

    case = getCase('periodicChannel')
    assert case is periodicChannelCase
    assert case.params['shifting'] and case.params['shiftScheme'] == 'michel2022'
    assert case.params['measurePlateLoad']
    spec = CaseSpec(scheme=case.scheme, params={**case.params, 'wallRepresentation': 'fluxbridge'}).merged(**case.defaults).merged(
        nSteps=3, device='cpu', precision='float32', execution='eager', plot=False, store=False,
        show=False, video=False, progress=False, quiet=True)
    calls = []
    original = FluxBridgeWall.characteristic

    def characteristic(self, state, *, fluid=None):
        result = original(self, state, fluid=fluid)
        calls.append(float(result.max()))
        return result

    monkeypatch.setattr(FluxBridgeWall, 'characteristic', characteristic)
    run_result = run(case, spec)
    assert not run_result.diverged and len(run_result.trajectory) == 4
    assert len(calls) >= 3 and min(calls) > 0.
    final = run_result.trajectory[-1]
    assert final['plateLoad'] != 0.
    assert final['plateLoad'] == pytest.approx(final['platePressureLoad'] + final['plateViscousLoad'])
