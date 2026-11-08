"""Repeated mask-dilation dispatch inside accepted dam-break stages."""
from dataclasses import replace
from functools import wraps
import os,json
import pytest,torch
from warpSPH.runner import run as run_case
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPHCore._backend import OPERATORS

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native operator selection required')


def test_native_dilation_accepted_dambreak_steps(monkeypatch):
    from warpSPH.modules.surfaceDetection.native import nt_surface
    from warpSPH.modules.surfaceDetection.wp_dilate import _DILATE_SURFACE_MASK
    from warpSPHCore.autograd.operator_spec import launchOperator
    from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme,NormalSource
    original=nt_surface._dilate_mask;backend=['native'];in_step=[False]
    calls={'native':0,'warp':0};step_calls={'native':[],'warp':[]};peaks={'native':0.,'warp':0.}
    def selected(ctx,extras):
        result=original(ctx,extras) if backend[0]=='native' else launchOperator(_DILATE_SURFACE_MASK,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:
            calls[backend[0]]+=1;peaks[backend[0]]=max(peaks[backend[0]],float(result.detach().abs().max()))
        return result
    monkeypatch.setattr(nt_surface,'_dilate_mask',selected)
    def configure(ctx):
        dambreakCase.configureScheme(ctx)
        surface=ctx.schemeConfig.surfaceDetectionConfig
        surface.active=True;surface.scheme=SurfaceDetectionScheme.Barecasco;surface.normalSource=NormalSource.LambdaGrad;surface.expansionIterations=2
    def build(ctx):
        system=dambreakCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;before=calls[backend[0]]
            try:return step(*a,**k)
            finally:in_step[0]=False;step_calls[backend[0]].append(calls[backend[0]]-before)
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    fixture=replace(dambreakCase,configureScheme=configure,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='sun2017DeltaSPH',dim=2,nx=12,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    print(json.dumps(dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),precision=str(native.state.state.positions.dtype),timings={name:dict(wall_seconds=result.wallTime,mean_step_ms=float(result.series('stepTime_ms')[-result.nSteps:].mean()),last_two_step_ms=float(result.series('stepTime_ms')[-2:].mean()),step_ms=result.series('stepTime_ms')[-result.nSteps:].tolist(),steps=result.nSteps) for name,result in [('warp',control),('native',native)]},scope='Dispatch-observed three-step fixture; setup included in wall time'),sort_keys=True),flush=True)
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp'] and min(peaks.values())>0
    assert len(step_calls['native'])>=3 and step_calls['native']==step_calls['warp']
    assert all(n>0 for n in step_calls['native']+step_calls['warp'])
    for field in ('positions','velocities','pressures','densities','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field)
        assert a.isfinite().all()
        torch.testing.assert_close(a,b,rtol=4e-5 if a.dtype==torch.float32 else 3e-9,atol=4e-6 if a.dtype==torch.float32 else 3e-10)
