"""Covariance/count dispatch inside accepted Sun delta-SPH dam-break stages."""
from dataclasses import replace
from functools import wraps
import os
import pytest
import torch
from warpSPH.runner import run as run_case
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPHCore._backend import OPERATORS
from warpSPHCore.enumTypes import WarpOperation

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native core selection required')


def test_native_covariance_accepted_delta_dambreak_steps(monkeypatch):
    import warpSPHCore.coreOperations.native.nt_corrected as corrected
    original=corrected.compute
    backend=['native'];in_step=[False];calls={'native':0,'warp':0};peaks={'native':0.,'warp':0.}
    counted={'native':0,'warp':0};step_calls={'native':[],'warp':[]}
    def selected(q,r,d,p,adj,qvalue,rvalue,qvolume=None,rvolume=None,crk=None,gh=None,renorm=None,**kw):
        if p.operation!=WarpOperation.Covariance:
            return original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        if backend[0]=='native':
            result=original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        else:
            from warpSPHCore.coreOperations.native.wp_covariance import _computeSPHCovariance_stateBackend
            result=_computeSPHCovariance_stateBackend(q,p,d,referenceParticles=r,adjacency=adj,
                queryVolumes=qvolume,referenceVolumes=rvolume,crkState=crk,
                gradHState=gh,renormalizationState=renorm,returnNumNeighbors=kw.get('return_neighbor_counts',False))
        if in_step[0]:
            calls[backend[0]]+=1
            counted[backend[0]]+=isinstance(result,tuple)
            peaks[backend[0]]=max(peaks[backend[0]],float((result[0] if isinstance(result,tuple) else result).detach().abs().max()))
        return result
    monkeypatch.setattr(corrected,'compute',selected)
    def build(ctx):
        system=dambreakCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;before=calls[backend[0]]
            try:return step(*a,**k)
            finally:
                in_step[0]=False
                step_calls[backend[0]].append(calls[backend[0]]-before)
        ctx.bundle=replace(ctx.bundle,stepFunction=observed)
        return system
    fixture=replace(dambreakCase,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),
            scheme='sun2017DeltaSPH',dim=2,nx=12,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3
    assert not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp']
    assert peaks['native']>.1 and peaks['warp']>.1
    assert counted['native']>0 and counted['native']==counted['warp']
    assert len(step_calls['native'])>=native.nSteps
    assert step_calls['native']==step_calls['warp']
    assert all(n>0 for n in step_calls['native']+step_calls['warp'])
    for field in ('positions','velocities','pressures','densities','supports'):
        expected=getattr(control.state.state,field);actual=getattr(native.state.state,field)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=4e-5 if actual.dtype==torch.float32 else 3e-9,
                                   atol=4e-6 if actual.dtype==torch.float32 else 3e-10)
