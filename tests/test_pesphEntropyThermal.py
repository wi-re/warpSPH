"""Energy and entropy oracles for the explicit nonlocal thermal policy."""
from dataclasses import replace
import pytest
import torch
from test_pesphOperators import setup,cubic,adjacency,DOUBLE,TOL
from warpSPH.enumTypes import PESPHVariant,ViscositySwitch
from warpSPH.modules.pesph.operators import computePressureState
from warpSPH.modules.pesph.entropyHeating import entropyEnergyGradient,entropyTemperature,entropyHeatingRate
from warpSPH.modules.dissipation.wp_conductivity import computeConductivityWarp
from warpSPHCore import OperationProperties,SupportScheme


def configured(dim=2,nx=6):
    state,cfg,scheme=setup(dim,nx)
    scheme.dissipation=True;scheme.entropyHeating='NonlocalThermal'
    scheme.viscositySwitchParams.scheme=ViscositySwitch.NoneSwitch
    state.alphas.fill_(1);state.alpha0s.fill_(1)
    return state,cfg,scheme


def dense_energy_gradient(state,cfg,gamma):
    W,_=cubic(state,cfg)
    A=state.entropies.detach().requires_grad_()
    w=state.masses*A.pow(1/gamma);y=W@w
    U=(w*y.pow(gamma-1)/(gamma-1)).sum()
    return U.detach(),torch.autograd.grad(U,A)[0]


@pytest.mark.parametrize('dim,nx',[(1,20),(2,6),(3,4)])
@pytest.mark.parametrize('gamma',[1.4,3.])
def test_conjugate_temperature_and_heat_match_dense_energy_and_entropy(dim,nx,gamma):
    state,cfg,scheme=configured(dim,nx);scheme.gamma=gamma;adj=adjacency(state,cfg)
    p=computePressureState(state,cfg,scheme,adj)
    state.pressures=p.pressures;state.internalEnergies=p.internalEnergies
    state.soundspeeds=p.soundspeeds
    U,expected=dense_energy_gradient(state,cfg,scheme.gamma)
    G=entropyEnergyGradient(state,p,cfg,scheme.gamma,adj)
    theta=entropyTemperature(state,G)
    torch.testing.assert_close(theta,state.entropies*expected/state.masses,rtol=4*TOL,atol=4*TOL)
    torch.testing.assert_close(torch.dot(state.masses,theta),U,rtol=4*TOL,atol=4*TOL)
    q=computeConductivityWarp(state,OperationProperties(kernel=cfg.kernel,
        supportMode=SupportScheme.KernelMeanSymmetric),cfg.domain,
        conductivityParams=scheme.diffusionParams,queryEnergies=theta,
        referenceEnergies=theta,adjacency=adj)
    power=state.masses*q
    assert power.abs().sum()>1e-6,'heat-transport control must be active'
    assert power.sum().abs()<8*TOL*power.abs().sum()
    rate=entropyHeatingRate(state,p,q,cfg,scheme,adj,energyGradient=G)
    assert torch.dot(expected,rate).abs()<12*TOL*power.abs().sum()
    entropy=(state.masses*rate/((scheme.gamma-1)*state.entropies)).sum()
    assert entropy>0,'active thermal conduction must increase discrete entropy'


@pytest.mark.skipif(not DOUBLE,reason='strict independent full-power oracle uses float64')
@pytest.mark.parametrize('adaptive',[False,True])
def test_full_thermal_rhs_closes_power_and_increases_entropy(adaptive):
    from test_pesphNumerics import adaptive as adaptive_system
    from test_pesphHamiltonian import independent_gradient
    from warpSPH.systems.pesph import PESPHSystem
    from warpSPH.modules.pesph.stage import refreshPESPHState
    from warpSPH.schemes.compressible.pesph import pesphStep
    state,cfg,scheme=configured()
    if adaptive:system,scheme=adaptive_system(state,cfg,scheme)
    else:system=PESPHSystem(state=state,domain=cfg.domain)
    p=refreshPESPHState(system,cfg,scheme)
    _,GX=independent_gradient(system,cfg,scheme)
    _,GA=dense_energy_gradient(state,cfg,scheme.gamma)
    update,*_=pesphStep(system,1e-5,cfg,scheme)
    terms=torch.stack(((GX*update.dxdt).sum(),torch.dot(GA,update.dAdt),
        (state.masses[:,None]*state.velocities*update.dvdt).sum()))
    assert terms.abs().sum()>1e-5
    assert abs(terms.sum())<2e-10*terms.abs().sum()
    assert (state.masses*update.dAdt/((scheme.gamma-1)*state.entropies)).sum()>0


def test_policy_roundtrip_restrictions_and_legacy_guard():
    from warpSPH.configurations.pesph import PESPHConfig,pesphConfigToDict,dictToPESPHConfig
    from warpSPH.configurations.moduleConfigurations.diffusionParameters import ViscosityTerms
    _,_,scheme=configured();scheme.validate()
    assert pesphConfigToDict(dictToPESPHConfig(pesphConfigToDict(scheme)))==pesphConfigToDict(scheme)
    with pytest.raises(ValueError,match='entropy variant'):
        replace(scheme,variant=PESPHVariant.PressureEnergy).validate()
    scheme.diffusionParams.thermalConductivityTerm=ViscosityTerms.Monaghan1992.value
    with pytest.raises(ValueError,match='symmetric positive'):scheme.validate()
    with pytest.raises(ValueError,match='dissipation'):
        PESPHConfig(variant=PESPHVariant.PressureEntropy).validate()


def test_typed_runner_resolves_explicit_thermal_policy():
    from warpSPH.cases import importAll
    from warpSPH.runner import RunConfiguration
    importAll()
    ctx=RunConfiguration('sod',simulation={'device':'cpu'},solver={'scheme':'PESPH',
        'variant':'PressureEntropy','entropyHeating':'NonlocalThermal',
        'entropyInitialization':'ThermalEnergy'}).prepare()
    assert ctx.schemeConfig.entropyHeating=='NonlocalThermal'
