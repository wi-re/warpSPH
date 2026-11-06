"""Laplacian dispatch inside accepted wave-equation stages."""
from dataclasses import replace
from functools import wraps
import os
import pytest
import torch
from warpSPH.runner import run as run_case
from warpSPH.cases.demos.waveEquation import waveEquationCase
from warpSPHCore._backend import OPERATORS
from warpSPHCore.enumTypes import WarpOperation

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native core selection required')


def test_native_laplacian_accepted_wave_steps(monkeypatch):
    import warpSPHCore.coreOperations.native.nt_corrected as corrected
    original=corrected.compute
    backend=['native'];in_step=[False];calls={'native':0,'warp':0};peaks={'native':0.,'warp':0.}
    def selected(q,r,d,p,adj,qvalue,rvalue,qvolume=None,rvolume=None,crk=None,gh=None,renorm=None,**kw):
        if p.operation!=WarpOperation.Laplacian:
            return original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        if backend[0]=='native':
            result=original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        else:
            from warpSPHCore.coreOperations.native.wp_laplacian import _computeSPHLaplacian_stateBackend
            result=_computeSPHLaplacian_stateBackend(q,r,d,p,adj,qvalue,rvalue,
                queryVolumes=qvolume,referenceVolumes=rvolume,crkState=crk,
                gradHState=gh,renormalizationState=renorm)
        if in_step[0]:
            calls[backend[0]]+=1
            peaks[backend[0]]=max(peaks[backend[0]],float(result.detach().abs().max()))
        return result
    monkeypatch.setattr(corrected,'compute',selected)
    def build(ctx):
        system=waveEquationCase.buildSystem(ctx);step=ctx.stepFunction
        # The legacy wave sampler allocates these fields in the default dtype.
        for name in ('u','v','c','damping'):
            setattr(system.state,name,getattr(system.state,name).to(system.state.positions.dtype))
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True
            try:return step(*a,**k)
            finally:in_step[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed)
        return system
    fixture=replace(waveEquationCase,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),
            dim=2,nx=12,nSteps=3,maxDt=.0001,tLimit=.002,plot=False,video=False,
            store=False,progress=False,show=False,quiet=True,params=dict(domainDamping=False))
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3
    assert not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp']
    assert peaks['native']>1 and peaks['warp']>1
    for field in ('positions','u','v','supports'):
        expected=getattr(control.state.state,field);actual=getattr(native.state.state,field)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=4e-5 if actual.dtype==torch.float32 else 3e-9,
                                   atol=4e-6 if actual.dtype==torch.float32 else 3e-10)
