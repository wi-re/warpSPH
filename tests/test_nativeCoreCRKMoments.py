"""Raw moment dispatch inside accepted two-material CRKSPH stages."""
from dataclasses import replace
from functools import wraps
import os
import pytest
import torch
from warpSPH.runner import run as run_case
from warpSPHCore._backend import OPERATORS

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native core selection required')


def test_native_moments_accepted_crk_two_gas_steps(monkeypatch):
    """Primal six-moment evidence inside every accepted CRKSPH evaluation."""
    import warpSPHCore.crk.native.nt_moments as moments
    from warpSPHCore.autograd.operator_spec import SPHContext,launchOperator
    from warpSPHCore.crk.crk_moments import _CRK_MOMENTS_SPEC
    from warpSPHCore.autograd.operator_spec import Corrections
    from warpSPHCore.radiusSearch import ChunkedAdjacency
    from warpSPH.cases.compressible.twoGasSod import twoGasSodCase
    original=moments.computeCRKMoments
    backend=['native'];in_step=[False];calls={'native':0,'warp':0};peaks={'native':0.,'warp':0.};step_calls={'native':[],'warp':[]}
    def selected(q,p,d,queryVolumes,referenceVolumes,adjacency=None,referenceParticles=None):
        if backend[0]=='native':result=original(q,p,d,queryVolumes,referenceVolumes,adjacency,referenceParticles)
        else:
            assert not isinstance(adjacency,ChunkedAdjacency)
            spec=_CRK_MOMENTS_SPEC
            result=launchOperator(spec,SPHContext(query=q,properties=p,domain=d,adjacency=adjacency,reference=referenceParticles,corrections=Corrections(volumes=(queryVolumes,referenceVolumes))))
            result=(*result[:5],result[5].reshape(-1,d.dim,d.dim,d.dim),result[6])
        if in_step[0]:
            calls[backend[0]]+=1
            peaks[backend[0]]=max(peaks[backend[0]],max(float(x.detach().abs().max()) for x in result[:6]))
        return result
    monkeypatch.setattr(moments,'computeCRKMoments',selected)
    def build(ctx):
        system=twoGasSodCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;before=calls[backend[0]]
            try:return step(*a,**k)
            finally:
                in_step[0]=False;step_calls[backend[0]].append(calls[backend[0]]-before)
        ctx.bundle=replace(ctx.bundle,stepFunction=observed)
        return system
    fixture=replace(twoGasSodCase,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),
            scheme='CRKSPH',dim=1,nx=64,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3
    assert not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp']
    assert peaks['native']>0 and peaks['warp']>0
    assert len(step_calls['native'])>=native.nSteps and step_calls['native']==step_calls['warp']
    assert all(n>0 for n in step_calls['native']+step_calls['warp'])
    for field in ('positions','velocities','internalEnergies','densities','supports'):
        expected=getattr(control.state.state,field);actual=getattr(native.state.state,field)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=4e-5 if actual.dtype==torch.float32 else 3e-9,
                                   atol=4e-6 if actual.dtype==torch.float32 else 3e-10)
