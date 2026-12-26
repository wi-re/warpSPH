"""Small Warp fixtures for the Phantom v1.0 derivative and viscosity paths."""

from types import SimpleNamespace

import pytest

import torch
import warp as wp

from warpSPHCore import adjacencyData, get_torch_precision
from warpSPHCore.type_config import index_t, offset_t
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.spmhd.neighbors import _domain, makeKernelTable
from warpSPH.modules.spmhd.rates import launchPhantomViscosityTarget, launchRates
from warpSPH.systems.spmhd import SPMHDUpdate


def _array(values):
    return torch.tensor(values, dtype=get_torch_precision())


def _config():
    return SPMHDConfig(3, (-1.,) * 3, (1.,) * 3, .14, 5. / 3., .5, .05, ikernel=3,
                       hfact=1., ihvar=3, imhd=1, alphaMin=0., alphaBMin=1., cleanSigma=1.)


def _adjacency(config, count):
    csr = adjacencyData()
    csr.neighborList = wp.array([j for i in range(count) for j in range(count) if i != j],
                                dtype=index_t, device='cpu')
    csr.neighborOffsets = wp.array([i * (count - 1) for i in range(count)], dtype=offset_t, device='cpu')
    csr.numNeighbors = wp.array([count - 1] * count, dtype=wp.int32, device='cpu')
    return SimpleNamespace(adjacency=csr, domain=_domain(config.xmin, config.xmax, (True,) * 3, 'cpu'),
                           table=makeKernelTable(config.dim, config.ikernel, 'cpu'))


def _assert(actual, expected):
    tolerance = 2.e-12 if actual.dtype == torch.float64 else 1.e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_phantom_pair_rates():
    config = _config()
    rho, h, m, u = _array([1.3, .65]), _array([.14, .24]), _array([.15, .15]), _array([.67, 2.8])
    magnetic = _array([[.85, .1, .25], [.35, .7, -.21]])
    velocity = _array([[.25, .30, -.39], [.05, .13, .36]])
    state = SimpleNamespace(
        positions=_array([[.12, .20, .53], [.21, .32, .42]]), velocities=velocity,
        field=magnetic/rho[:, None], masses=m, densities=rho, smoothingLengths=h,
        omega=_array([.98, 1.12]), internalEnergies=u, viscosity=_array([.12, .27]),
        resistivity=_array([1., 1.]), cleaning=_array([.08, -.17]),
        kinds=torch.zeros(2, dtype=torch.int32),
    )
    result = SPMHDUpdate.allocate(state)
    result.drhodt.zero_()
    launchRates(state, config, _adjacency(config, 2), result)

    delta = state.positions[0] - state.positions[1]
    normal = delta / delta.norm()
    q = delta.norm() / h
    radial = (-5. * (3. - q).clamp_min(0.).pow(4) + 30. * (2. - q).clamp_min(0.).pow(4)
              - 75. * (1. - q).clamp_min(0.).pow(4)) / (120. * 3.1415926536)
    gradient = radial / (h.pow(4) * state.omega)
    p = (config.gamma - 1.) * rho * u
    b2 = magnetic.square().sum(1)
    wave = ((config.gamma*p + b2) / rho).sqrt()
    jumpV = velocity[0] - velocity[1]
    jumpB = magnetic[0] - magnetic[1]
    approach = jumpV @ normal
    projection = magnetic @ normal
    signs = _array([1., -1.])
    limitV = (wave - config.beta * approach).max()
    pairViscosity = .5 * (state.viscosity * wave - config.beta * approach) * gradient / rho
    pressureForce = ((p + .5*b2) * gradient / rho.square()).sum()
    symmetric = (projection * gradient / rho.square()).sum()
    tension = (magnetic * (projection * gradient / rho.square())[:, None]).sum(0)
    correction = ((10. - 2.*p/b2) / 8.).clamp(0., 1.)
    force = tension - normal*(pressureForce - pairViscosity.sum()*approach)
    _assert(result.dvdt, (m*signs)[:, None] * (force - (correction*symmetric)[:, None]*magnetic))
    drho = m * approach * gradient
    _assert(result.drhodt, drho)
    _assert(result.dhdt, -h/3. * (drho/rho).float().to(rho.dtype))

    cleans = state.cleaning * wave
    gradPsi = -(m*signs*(cleans*gradient/rho.square()).sum())[:, None]*normal
    resistivity = .5 * (jumpV - approach*normal).norm() * (gradient/rho.square()).sum()
    ideal = -(m*gradient*projection/rho.square())[:, None]*jumpV
    _assert(result.dbdt, ideal + (m*signs*resistivity)[:, None]*jumpB + gradPsi)
    conduction = .5 * ((p[0]-p[1]).abs()*2./rho.sum()).sqrt() * (gradient/rho).sum()
    heating = -pairViscosity*approach.square() - .5*resistivity*jumpB.square().sum()
    _assert(result.dudt, p/rho.square()*drho + m*(heating + conduction*(u[0]-u[1])*signs))
    divB = -(m / rho) * (jumpB @ normal) * gradient
    _assert(result.cleaningDivergence, divB)
    _assert(result.divergence, divB.float().to(rho.dtype))
    _assert(result.dphidt, -wave*divB + (.5*drho/rho - wave/h)*state.cleaning)
    _assert(result.dtCourant, h/limitV)
    _assert(result.dtClean, .5*h/wave)
    _assert(result.dtForce, (h/result.dvdt.norm(dim=1)).sqrt())
    assert torch.count_nonzero(result.dalphadt) == 0

    magneticPower = (gradPsi * magnetic).sum(1)
    scalarPower = state.cleaning*result.dphidt/rho - .5*state.cleaning.square()*drho/rho.square()
    _assert((m*(magneticPower + scalarPower)).sum(), -result.cleaningDamping.sum())


@pytest.mark.parametrize('evaluatedLength', [None, .27])
def test_phantom_viscosity_target_is_exact_for_affine_fields(evaluatedLength):
    config = _config()
    positions = _array([[0., 0., 0.], [.11, 0., 0.], [0., .16, 0.], [0., 0., .13]])
    gradV = _array([[-.4, .2, 0.], [-.3, -.2, 0.], [0., 0., .1]])
    gradA = _array([[-.36, 0., .23], [0., .04, .05], [.12, .2, -.31]])
    h = _array([.25] * len(positions))
    state = SimpleNamespace(positions=positions, velocities=positions @ gradV.T,
                            masses=_array([.014] * len(positions)), densities=torch.ones_like(h),
                            smoothingLengths=h, internalEnergies=_array([.72] * len(positions)))
    drho = _array([.4, .0, -.17, .5])
    target = torch.empty_like(h)
    evaluatedH = None if evaluatedLength is None else torch.full_like(h, evaluatedLength)
    launchPhantomViscosityTarget(state, config, _adjacency(config, len(positions)), positions @ gradA.T,
                                 drho, target, evaluatedH=evaluatedH)
    derivative = gradA.trace() - (gradV @ gradV).trace()
    compression2 = drho.clamp_min(0.).square()
    curl2 = (gradV[1, 0]-gradV[0, 1]).square()
    cs2 = config.gamma * (config.gamma - 1.) * state.internalEnergies
    sampledH = h if evaluatedH is None else evaluatedH
    expected = 10.*sampledH.square()*(-derivative)*compression2/((compression2+curl2)*cs2)
    _assert(target, expected.clamp(0., 1.).float().to(h.dtype))
    assert torch.equal(state.smoothingLengths, torch.full_like(h, .25))
