"""Interpolation dispatch inside accepted pressure-entropy Sod stages."""
from dataclasses import replace
from functools import wraps
import os
import pytest
import torch
from warpSPH.runner import RunConfiguration
from warpSPH.cases.compressible.sod import sodCase
from warpSPHCore._backend import OPERATORS
from warpSPHCore.enumTypes import WarpOperation

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native core selection required')


def test_native_interpolation_accepted_pesph_steps(monkeypatch):
    import warpSPHCore.coreOperations.native.nt_corrected as corrected
    original=corrected.compute
    backend=['native'];in_step=[False];calls={'native':0,'warp':0}
    def selected(q,r,d,p,adj,qvalue,rvalue,qvolume=None,rvolume=None,crk=None,gh=None,renorm=None,**kw):
        if p.operation!=WarpOperation.Interpolate:
            return original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        if in_step[0]:calls[backend[0]]+=1
        if backend[0]=='native':return original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        from warpSPHCore.coreOperations.native.wp_interpolate import _computeSPHInterpolant_stateBackend
        return _computeSPHInterpolant_stateBackend(q,r,d,p,adj,rvalue,queryVolumes=qvolume,referenceVolumes=rvolume,crkState=crk)
    monkeypatch.setattr(corrected,'compute',selected)
    def build(ctx):
        system=sodCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True
            try:return step(*a,**k)
            finally:in_step[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed)
        return system
    fixture=replace(sodCase,buildSystem=build)
    def run(name):
        backend[0]=name
        config=RunConfiguration('sod',simulation=dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),
            dim=1,nx=64,nSteps=3,maxDt=.0001,tLimit=.002,plot=False,video=False,
            store=False,progress=False,show=False,quiet=True),solver=dict(scheme='PESPH',
            variant='PressureEntropy',dissipation=True,entropyHeating='NonlocalThermal',entropyInitialization='ThermalEnergy'))
        return config.run(fixture)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3
    assert not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp']
    for field in ('positions','velocities','internalEnergies','densities','supports','entropies'):
        expected=getattr(control.state.state,field);actual=getattr(native.state.state,field)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=4e-5 if actual.dtype==torch.float32 else 3e-9,
                                   atol=4e-6 if actual.dtype==torch.float32 else 3e-10)
