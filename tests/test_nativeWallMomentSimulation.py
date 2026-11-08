"""Wall-moment dispatch inside bounded AC hydrostatic-column stages."""
from dataclasses import replace
from functools import wraps
import json,os
import pytest,torch
from warpSPH.runner import run as run_case
from warpSPH.cases.boundaries.hydrostaticColumn import hydrostaticColumnCase
from warpSPHCore._backend import OPERATORS
from _liu_contract import close
pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native operator selection required')


def test_native_wall_moment_accepted_ac_stages(monkeypatch):
    from warpSPH.modules.incompressible.native import nt_moments
    from warpSPH.modules.incompressible.wp_wallMoment import _WALL_MOMENT
    from warpSPHCore.autograd.operator_spec import launchOperator
    from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme,NormalSource
    original=nt_moments._wall;backend=['native'];in_step=[False]
    calls={'native':0,'warp':0};step_calls={'native':[],'warp':[]};peaks={'native':0.,'warp':0.}
    def selected(ctx,extras):
        result=original(ctx,extras) if backend[0]=='native' else launchOperator(_WALL_MOMENT,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:
            calls[backend[0]]+=1
            if result.device.type!='cuda' or not torch.cuda.is_current_stream_capturing():peaks[backend[0]]=max(peaks[backend[0]],float(result.detach().abs().max()))
        return result
    monkeypatch.setattr(nt_moments,'_wall',selected)
    def configure(ctx):
        hydrostaticColumnCase.configureScheme(ctx)
        surface=ctx.schemeConfig.surfaceDetectionConfig
        surface.active=True;surface.scheme=SurfaceDetectionScheme.ColorField;surface.normalSource=NormalSource.LambdaGrad
        ctx.schemeConfig.acParams.minPseudoIterations=4;ctx.schemeConfig.acParams.maxPseudoIterations=4
    def build(ctx):
        system=hydrostaticColumnCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;before=calls[backend[0]]
            try:return step(*a,**k)
            finally:in_step[0]=False;step_calls[backend[0]].append(calls[backend[0]]-before)
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    fixture=replace(hydrostaticColumnCase,configureScheme=configure,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='artificialCompressible',dim=2,nx=8,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=True,show=False,quiet=True,cudaGraph=os.environ.get('WARPSPH_TEST_DEVICE','cpu')=='cuda',pipelineOutputs=False)
    control=run('warp');native=run('native')
    print(json.dumps(dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),precision=str(native.state.state.positions.dtype),timings={name:dict(wall_seconds=result.wallTime,mean_step_ms=float(result.series('stepTime_ms')[-result.nSteps:].mean()),last_two_step_ms=float(result.series('stepTime_ms')[-2:].mean()),step_ms=result.series('stepTime_ms')[-result.nSteps:].tolist(),steps=result.nSteps) for name,result in [('warp',control),('native',native)]},scope='Three accepted AC steps, four fixed pseudo-iterations each; GPU graph enabled, captured dispatch/replay; setup included; video omitted for tiny A/B; no convergence/model-adoption claim'),sort_keys=True),flush=True)
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp'] and min(peaks.values())>0
    assert len(step_calls['native'])>=3 and step_calls['native']==step_calls['warp'] and sum(step_calls['native'])>0
    for field in ('positions','velocities','pressures','densities','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field);assert a.isfinite().all();close(a,b)
