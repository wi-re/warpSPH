"""Characteristic-velocity dispatch inside accepted Michel-shift dam-break stages."""
from dataclasses import replace
from functools import wraps
import json,os,time
import pytest,torch
from warpSPH.runner import run as run_case
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPHCore._backend import OPERATORS

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native operator selection required')


def test_native_velocity_accepted_michel_dambreak_steps(monkeypatch):
    from warpSPH.modules.shifting.native import nt_shift
    from warpSPH.modules.shifting.wp_michelUChar import _UCHAR
    from warpSPHCore.autograd.operator_spec import launchOperator
    from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme,NormalSource
    original=nt_shift._velocity;backend=['native'];in_step=[False]
    calls={'native':0,'warp':0};step_calls={'native':[],'warp':[]};peaks={'native':0.,'warp':0.}
    def selected(ctx,extras):
        result=original(ctx,extras) if backend[0]=='native' else launchOperator(_UCHAR,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:
            calls[backend[0]]+=1;peaks[backend[0]]=max(peaks[backend[0]],float(result.detach().abs().max()))
        return result
    monkeypatch.setattr(nt_shift,'_velocity',selected)
    from warpSPH.configurations.moduleConfigurations.shifting import ShiftingScheme,ShiftingProjectionScheme
    def configure(ctx):
        dambreakCase.configureScheme(ctx)
        surface=ctx.schemeConfig.surfaceDetectionConfig
        surface.active=True;surface.scheme=SurfaceDetectionScheme.ColorField;surface.normalSource=NormalSource.LambdaGrad
        shift=ctx.schemeConfig.shiftProperties;shift.active=True;shift.iterations=1;shift.scheme=ShiftingScheme.michel2022;shift.projectionScheme=ShiftingProjectionScheme.michel2022
    from warpSPH.systems.weaklyCompressible import WeaklyCompressibleSystem
    finalize=WeaklyCompressibleSystem.finalize
    @wraps(finalize)
    def observed(self,*a,**k):
        in_step[0]=True;before=calls[backend[0]]
        try:return finalize(self,*a,**k)
        finally:in_step[0]=False;step_calls[backend[0]].append(calls[backend[0]]-before)
    monkeypatch.setattr(WeaklyCompressibleSystem,'finalize',observed)
    fixture=replace(dambreakCase,configureScheme=configure)
    def run(name):
        backend[0]=name
        start=time.perf_counter()
        result=run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='sun2017DeltaSPH',dim=2,nx=12,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=True,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
        elapsed=time.perf_counter()-start;print(f'VELOCITY_STAGE {name} wall_s={elapsed:.6f} wall_ms_per_step={elapsed*1000/result.nSteps:.6f}',flush=True);return result
    control=run('warp');native=run('native')
    print(json.dumps(dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),precision=str(native.state.state.positions.dtype),timings={name:dict(wall_seconds=result.wallTime,mean_step_ms=float(result.series('stepTime_ms')[-result.nSteps:].mean()),last_two_step_ms=float(result.series('stepTime_ms')[-2:].mean()),step_ms=result.series('stepTime_ms')[-result.nSteps:].tolist(),steps=result.nSteps) for name,result in [('warp',control),('native',native)]},scope='Three accepted Michel stages; dispatch observation and setup included; tiny A/B omits video'),sort_keys=True),flush=True)
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp'] and min(peaks.values())>0
    assert len(step_calls['native'])>=3 and step_calls['native']==step_calls['warp']
    assert all(n>0 for n in step_calls['native']+step_calls['warp'])
    for field in ('positions','velocities','pressures','densities','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field)
        assert a.isfinite().all()
        from _liu_contract import close
        close(a,b)
