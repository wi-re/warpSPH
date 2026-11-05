"""Physical unit covariance must survive representable thermal/mass scales."""
from dataclasses import replace
import pytest
import torch
from test_pesphOperators import setup,adjacency,DOUBLE,TOL
from warpSPH.enumTypes import PESPHVariant
from warpSPH.modules.pesph.operators import computePressureState,computePressureForce


@pytest.mark.parametrize('backend',['warp','native'])
@pytest.mark.parametrize('variant',tuple(PESPHVariant))
@pytest.mark.parametrize('units',['thermal','mass'])
@pytest.mark.parametrize('direction',[-1,1])
def test_force_is_covariant_under_representable_unit_changes(monkeypatch,backend,variant,units,direction):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
    state,cfg,scheme=setup(dim=2,nx=6,variant=variant)
    scheme.adaptiveSupportCorrections=True
    state.velocities.zero_()
    state.totalEnergies=state.masses*state.internalEnergies
    adj=adjacency(state,cfg)
    pressure=computePressureState(state,cfg,scheme,adj)
    acceleration,work=computePressureForce(state,pressure,cfg,adj)
    assert acceleration.abs().max()>.1,'the force control must be active'
    if units=='thermal':
        exponent=(180 if variant is PESPHVariant.PressureEnergy else 240)if DOUBLE else(25 if variant is PESPHVariant.PressureEnergy else 30)
        scale=10.**(direction*exponent)
        changed=replace(state,totalEnergies=state.totalEnergies*scale,
                        internalEnergies=state.internalEnergies*scale,entropies=state.entropies*scale)
        forceScale=scale
    else:
        scale=10.**(direction*(240 if DOUBLE else 30))
        changed=replace(state,masses=state.masses*scale,densities=state.densities*scale,
                        totalEnergies=state.totalEnergies*scale,
                        entropies=state.entropies*scale**(1-scheme.gamma))
        forceScale=1.
    scaledPressure=computePressureState(changed,cfg,scheme,adj)
    actual,scaledWork=computePressureForce(changed,scaledPressure,cfg,adj)
    assert torch.isfinite(scaledPressure.pressureFactors).all()
    assert (scaledPressure.pressureFactors>0).all()
    assert torch.isfinite(actual).all() and torch.isfinite(scaledWork).all()
    torch.testing.assert_close(actual/forceScale,acceleration,rtol=TOL,atol=TOL)
    torch.testing.assert_close(scaledWork,work,rtol=0,atol=0)
