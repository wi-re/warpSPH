"""Core density dispatch through accepted Inutsuka stages, with an isolated control."""
from dataclasses import replace
from functools import wraps
import os
import pytest
import torch
from warpSPH.runner import RunConfiguration
from warpSPH.cases.compressible.sod import sodCase
from warpSPHCore._backend import OPERATORS

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native core selection required')


def test_native_density_accepted_inutsuka_steps(monkeypatch):
    import warpSPHCore.coreOperations.native.nt_density as density
    from warpSPHCore.coreOperations.native.wrapper import computeDensity
    original=density.computeDensity
    backend=['native'];in_step=[False];calls={'native':0,'warp':0}
    def selected(*args,**kwargs):
        if in_step[0]:calls[backend[0]]+=1
        if backend[0]=='native':return original(*args,**kwargs)
        return computeDensity(*args,**kwargs,backend='warp')
    monkeypatch.setattr(density,'computeDensity',selected)
    def build(ctx):
        system=sodCase.buildSystem(ctx)
        step=ctx.stepFunction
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
            store=False,progress=False,show=False,quiet=True),solver=dict(scheme='InutsukaGSPH'))
        return config.run(fixture)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3
    assert not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp']
    for field in ('positions','velocities','internalEnergies','densities','supports'):
        expected=getattr(control.state.state,field);actual=getattr(native.state.state,field)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=4e-5 if actual.dtype==torch.float32 else 3e-9,
                                   atol=4e-6 if actual.dtype==torch.float32 else 3e-10)
