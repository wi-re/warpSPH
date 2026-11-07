"""Nearest-surface dispatch inside accepted Michel-shift dam-break stages."""
from dataclasses import replace
from functools import wraps
import os
import pytest,torch
from warpSPH.runner import run as run_case
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPHCore._backend import OPERATORS

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native operator selection required')


def test_native_nearest_accepted_michel_dambreak_steps(monkeypatch):
    from warpSPH.modules.surfaceDetection.native import nt_surface
    from warpSPH.modules.surfaceDetection.wp_nearestSurfaceNormal import _NEAREST_SURFACE_NORMAL
    from warpSPHCore.autograd.operator_spec import launchOperator
    from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme,NormalSource
    original=nt_surface._inherit;backend=['native'];in_step=[False]
    calls={'native':0,'warp':0};step_calls={'native':[],'warp':[]};peaks={'native':0.,'warp':0.};inherited={'native':False,'warp':False}
    def selected(ctx,extras):
        result=original(ctx,extras) if backend[0]=='native' else launchOperator(_NEAREST_SURFACE_NORMAL,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:
            calls[backend[0]]+=1;peaks[backend[0]]=max(peaks[backend[0]],float(result[1].detach().abs().max()));inherited[backend[0]]|=bool(((result[0]>0)&(result[0]<1e29)).any())
        return result
    monkeypatch.setattr(nt_surface,'_inherit',selected)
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
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='sun2017DeltaSPH',dim=2,nx=12,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp'] and min(peaks.values())>0 and all(inherited.values())
    assert len(step_calls['native'])>=3 and step_calls['native']==step_calls['warp']
    assert all(n>0 for n in step_calls['native']+step_calls['warp'])
    for field in ('positions','velocities','pressures','densities','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field)
        assert a.isfinite().all()
        torch.testing.assert_close(a,b,rtol=4e-5 if a.dtype==torch.float32 else 3e-9,atol=4e-6 if a.dtype==torch.float32 else 3e-10)
