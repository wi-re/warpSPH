"""Isolated checks of the captured SPMHD rate kernels."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from warpSPHCore import adjacencyData, get_torch_precision, scalar_t
from warpSPHCore.type_config import index_t, offset_t
from warpSPHCore.coreOperations._jvpCommon import buildDomainState
from warpSPH.configurations.spmhd import SPMHDConfig, spmhdDomain
from warpSPH.modules.spmhd.neighbors import makeKernelTable
from warpSPH.modules.spmhd.rates import launchRates
from warpSPH.modules.spmhd.pair_rates import vec3
from warpSPH.systems.spmhd import SPMHDUpdate


@pytest.fixture(params=['cpu', 'cuda:0'])
def device(request):
    if request.param == 'cuda:0' and not torch.cuda.is_available():
        pytest.skip('CUDA device unavailable')
    return request.param


def _array(values, device):
    return torch.tensor(values, dtype=get_torch_precision(), device=device)


def _assert(actual, expected):
    tolerance = 3.e-13 if actual.dtype == torch.float64 else 2.e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def _pairDomain(config, device='cpu'):
    return buildDomainState(spmhdDomain(config, device=device, dtype=get_torch_precision()))


def _pair(device, config):
    def array(value):
        return _array(value, device)
    position = array([[0.12, 0.20], [0.21, 0.32]])[:, :config.dim].contiguous()
    physical = array([[0.85, 0.10, 0.25], [0.35, 0.70, -0.21]])
    rho = array([1.30, 0.65])
    state = SimpleNamespace(
        positions=position, velocities=array([[0.25, 0.30, -0.39], [0.05, 0.13, 0.36]]),
        field=physical / rho[:, None] if config.imhd == 1 else physical,
        masses=array([0.15, 0.22]), densities=rho, smoothingLengths=array([0.14, 0.24]),
        omega=array([0.98, 1.12]), internalEnergies=array([0.67, 0.31]),
        viscosity=array([0.12, 0.27]), resistivity=array([0.08, 0.20]), cleaning=array([0.08, -0.17]),
        kinds=torch.zeros(2, dtype=torch.int32, device=device),
    )
    if config.iavlimu:
        state.conductivity = array([0.4, 0.7])
    csr = adjacencyData()
    csr.neighborList = wp.array([1, 0], dtype=index_t, device=device)
    csr.neighborOffsets = wp.array([0, 1], dtype=offset_t, device=device)
    csr.numNeighbors = wp.array([1, 1], dtype=wp.int32, device=device)
    neighbors = SimpleNamespace(
        adjacency=csr, domain=_pairDomain(config, device),
        table=makeKernelTable(config.dim, config.ikernel, device),
    )
    return state, neighbors


def _config(dim=2, **kwargs):
    return SPMHDConfig(dim, (-1.,) * dim, (1.,) * dim, .14, 5./3., 1., .1, **kwargs)


def _rates(state, config, neighbors):
    update = SPMHDUpdate.allocate(state)
    update.drhodt.copy_(_array([.12, .16], state.positions.device))
    launchRates(state, config, neighbors, update)
    return update


def _pairGeometry(state, config, neighbors):
    delta = state.positions[0] - state.positions[1]
    normal = state.field.new_zeros(3)
    normal[:config.dim] = delta / delta.norm()
    h = state.smoothingLengths
    table = neighbors.table
    q2 = delta.dot(delta) / h.square()
    scaled = q2 / table.step
    lower = scaled.floor().long()
    # Independently interpolate the release table, then apply physical scaling.
    gradient = torch.as_tensor(table.gradient.numpy(), device=h.device)
    radial = torch.lerp(gradient[lower], gradient[lower+1], scaled-lower)
    return normal, radial / h.pow(config.dim+1) / state.omega


def _magnetic(state, config):
    return state.field * state.densities[:, None] if config.imhd == 1 else state.field


@pytest.mark.parametrize('config', [
    _config(imhd=1, ikernel=3, alphaUMin=0., alphaBMin=0.),
    _config(imhd=11, alphaUMin=1., alphaBMin=.1),
    _config(imhd=11, iavlimu=1, alphaUMin=0., alphaBMin=0.),
    _config(imagforce=2, backgroundBx=.75),
    _config(imhd=1, imagforce=2, alphaMin=0., iavlim=1),
    _config(1, imagforce=5, iavlimB=2),
    _config(1, imhd=1, imagforce=2, backgroundBx=1.410474, alphaBMin=.75),
])
def test_pair_rates_match_force_induction_and_dissipation(device, config):
    state, neighbors = _pair(device, config)
    result = _rates(state, config, neighbors)

    n, gradient = _pairGeometry(state, config, neighbors)
    b = _magnetic(state, config)
    rho, h, m, u = state.densities, state.smoothingLengths, state.masses, state.internalEnergies
    p = (config.gamma - 1.) * rho * u
    b2 = b.square().sum(dim=1)
    wave2 = (config.gamma*p + b2)/rho
    c = 2. * (config.gamma*p).sqrt() * (b @ n) / rho
    fast = .5 * ((wave2+c).sqrt() + (wave2-c).sqrt())
    jumpV = state.velocities[0] - state.velocities[1]
    jumpB = b[0] - b[1]
    approach = jumpV @ n
    viscSpeed = .5 * (fast.sum() - config.beta*approach).clamp_min(0.)
    magSpeed = .5 * fast.sum() + approach.abs()
    courantSpeed = torch.maximum(magSpeed, .5 * (fast.sum() + config.beta*approach.abs()))
    reciprocalMean = rho.reciprocal().mean()
    alpha = state.viscosity.mean()
    alphaB = state.resistivity.mean() if config.iavlimB else config.alphaBMin
    meanGradient = gradient.mean()
    viscosity = alpha * viscSpeed * approach.clamp_max(0.) * meanGradient * reciprocalMean
    projectedField = b @ n
    symmetricWeight = (projectedField * gradient / rho.square()).sum()
    anisotropy = (b * (projectedField * gradient / rho.square())[:, None]).sum(dim=0)
    stress = -n * (((p + .5*b2) * gradient/rho.square()).sum() - viscosity)
    if config.imagforce == 5:
        difference = ((b[1]*projectedField[1] - b[0]*projectedField[0])*meanGradient/rho.prod())
        forces = torch.stack((stress + difference, -stress + difference))
    elif config.imagforce == 2:
        offset = (.5*b2 - p).max().clamp_min(config.backgroundBx)
        antisymmetric = anisotropy + stress - n * offset * (gradient / rho.square()).sum()
        forces = torch.stack((antisymmetric, -antisymmetric))
    else:
        antisymmetric = anisotropy + stress
        forces = torch.stack((antisymmetric - b[0]*symmetricWeight, -antisymmetric + b[1]*symmetricWeight))
    _assert(result.dvdt, m.flip(0)[:, None] * forces)

    signs = _array([1., -1.], device)
    resistivity = alphaB * magSpeed * meanGradient * reciprocalMean.square()
    ideal = -(m.flip(0) * gradient * projectedField / rho)[:, None] * jumpV
    physicalRate = ideal + (rho * m.flip(0) * signs * resistivity)[:, None] * jumpB
    nativeRate = (physicalRate/rho[:, None] if config.imhd == 1 else
                  physicalRate + b*(result.drhodt/rho)[:, None])
    _assert(result.dbdt, nativeRate)

    alphaU = state.conductivity.mean() if config.iavlimu else config.alphaUMin
    conductive = alphaU * ((p[0]-p[1]).abs()*reciprocalMean).sqrt() * meanGradient * reciprocalMean
    irreversible = -.5 * (viscosity*approach + resistivity*jumpB.square().sum())
    _assert(result.dudt, p/rho.square() * result.drhodt +
            m.flip(0) * (irreversible + conductive*(u[0]-u[1])*signs))
    _assert(result.dtCourant, (h.min()/courantSpeed).expand_as(h))
    _assert(result.dtForce, (h/result.dvdt.norm(dim=1)).sqrt())
    avCoefficient = torch.maximum(alpha, torch.as_tensor(alphaB, dtype=alpha.dtype, device=device))
    avCoefficient = avCoefficient.clamp_min(alphaU)
    _assert(result.dtAV, (h.min()/(avCoefficient*viscSpeed)).expand_as(h))
    _assert(result.divergence, -m.flip(0)/rho * (jumpB @ n) * meanGradient)
    _assert(result.cleaningDivergence, -m.flip(0)/rho * (jumpB @ n) * gradient)
    _assert(result.symmetricDivergence, rho * m.flip(0) * signs * symmetricWeight)
    decay = config.avdecayconst * wave2.sqrt()/h
    compression = math.log(4.)/math.log((config.gamma+1.)/(config.gamma-1.))
    source = compression * (result.drhodt/rho).clamp_min(0.)
    if config.iavlim == 2:
        source *= 2.-state.viscosity
    _assert(result.dalphadt, (config.alphaMin-state.viscosity)*decay + source)
    if config.iavlimu:
        distance = (state.positions[0]-state.positions[1]).norm()
        laplacian = (m/rho).flip(0) * (u - u.flip(0)) * gradient / distance
        _assert(result.dalphaUdt, (config.alphaUMin-state.conductivity)*decay + h*laplacian.abs()/u.sqrt())
    else:
        assert result.dalphaUdt is None
    if config.iavlimB:
        curl = m.flip(0)[:, None]/rho[:, None] * torch.linalg.cross(jumpB, n) * meanGradient
        source = torch.maximum(curl.norm(dim=1), 10.*result.divergence.abs())/rho.sqrt()
        _assert(result.dalphaBdt, (config.alphaBMin-state.resistivity)*decay +
                source*(2.-state.resistivity))
    else:
        assert torch.count_nonzero(result.dalphaBdt) == 0


@pytest.mark.parametrize('imhd', [1, 11])
def test_legacy_and_active_cleaning(device, imhd):
    config = _config(imhd=imhd)
    state, neighbors = _pair(device, config)
    base = _rates(state, config, neighbors)
    legacy = _rates(state, replace(config, idivbzero=2), neighbors)
    h, rho, m, phi = state.smoothingLengths, state.densities, state.masses, state.cleaning
    speedGlobal = h.min()/base.dtCourant.min()
    _assert(legacy.dphidt, -speedGlobal.square()*base.divergence -
            config.psidecayfact*phi*speedGlobal/h)
    assert torch.equal(base.dbdt, legacy.dbdt)
    assert torch.count_nonzero(legacy.cleaningGradient[:, :2]) == 4

    sigma = .3
    active = _rates(state, replace(config, cleanSigma=sigma), neighbors)
    b = _magnetic(state, config)
    speedLocal = (config.gamma*(config.gamma-1.)*state.internalEnergies + b.square().sum(dim=1)/rho).sqrt()
    _assert(active.dtClean, h/speedLocal)
    _assert(active.dphidt, -speedLocal*active.cleaningDivergence +
            (.5*active.drhodt/rho - sigma*speedLocal/h)*phi)
    magneticDifference = active.dbdt - base.dbdt
    _assert(magneticDifference, active.cleaningGradient)
    if imhd == 1:
        magneticDifference = magneticDifference * rho[:, None]
    magneticPower = (magneticDifference*b).sum(dim=1)/rho
    scalarPower = phi*active.dphidt/rho - .5*phi.square()*active.drhodt/rho.square()
    _assert(active.cleaningEnergy, .5*m/rho*phi.square())
    _assert((m*(magneticPower+scalarPower)).sum(), -active.cleaningDamping.sum())
    assert active.cleaningDamping.min() > 0.
    assert torch.equal(active.dvdt, base.dvdt)
    assert torch.equal(active.dudt, base.dudt)


def test_reservoir_rate_and_pair_bounds(device):
    config = _config(1, imagforce=5)
    state, neighbors = _pair(device, config)
    base = _rates(state, config, neighbors)
    state.kinds[0] = 1
    fixed = _rates(state, config, neighbors)
    assert torch.count_nonzero(fixed.dxdt[0]) == torch.count_nonzero(fixed.dvdt[0]) == 0
    assert torch.count_nonzero(fixed.dbdt[0]) == 0
    assert fixed.dudt[0] == fixed.dalphadt[0] == 0.
    assert fixed.dtForce[0] == 1.e6
    assert torch.equal(fixed.dvdt[1], base.dvdt[1])
    assert torch.equal(fixed.dtCourant, base.dtCourant)
    assert torch.equal(fixed.dtAV, base.dtAV)


@wp.kernel
def _rateLoss(
    dv: wp.array(dtype=vec3), db: wp.array(dtype=vec3),
    du: wp.array(dtype=scalar_t), dphi: wp.array(dtype=scalar_t),
    loss: wp.array(dtype=scalar_t),
):
    a = vec3(scalar_t(.1), scalar_t(.2), scalar_t(-.3))
    b = vec3(scalar_t(.2), scalar_t(-.4), scalar_t(.1))
    loss[0] = (wp.dot(dv[0] - dv[1], a) + wp.dot(db[0] - db[1], b)
               + scalar_t(.2)*(du[0] - du[1]) + scalar_t(.3)*(dphi[1] - dphi[0]))


def test_rate_directional_derivative(device):
    config = _config(cleanSigma=.3)
    state, neighbors = _pair(device, config)
    update = SPMHDUpdate.allocate(state)
    update.drhodt.copy_(_array([.12, .16], device))
    differentiable = (state.positions, state.velocities, state.field, state.cleaning)
    directions = tuple(torch.linspace(-.23, .35, a.numel(), dtype=a.dtype, device=device).reshape_as(a)
                       for a in differentiable)
    initial = tuple(a.clone() for a in differentiable)
    for value in (*differentiable, update.dvdt, update.dbdt, update.dudt, update.dphidt):
        value.requires_grad_(True)
    loss = wp.zeros(1, dtype=scalar_t, device=device, requires_grad=True)
    outputs = (wp.from_torch(update.dvdt, dtype=vec3), wp.from_torch(update.dbdt, dtype=vec3),
               wp.from_torch(update.dudt), wp.from_torch(update.dphidt))
    with wp.Tape() as tape:
        launchRates(state, config, neighbors, update)
        wp.launch(_rateLoss, 1, inputs=[*outputs, loss], device=device)
    tape.backward(loss)
    analytic = tuple((a.grad * d).sum().item() for a, d in zip(differentiable, directions))

    def objective(value, origin, direction, scale):
        value.copy_(origin + scale*direction)
        launchRates(state, config, neighbors, update)
        wp.launch(_rateLoss, 1, inputs=[*outputs, loss], device=device)
        return loss.numpy()[0]

    eps, tolerance = (1.e-6, 5.e-8) if state.positions.dtype == torch.float64 else (1.e-3, 5.e-3)
    with torch.no_grad():
        for derivative, value, origin, direction in zip(analytic, differentiable, initial, directions):
            forward = objective(value, origin, direction, eps)
            backward = objective(value, origin, direction, -eps)
            value.copy_(origin)
            assert derivative == pytest.approx((forward-backward)/(2.*eps), rel=tolerance, abs=tolerance)
