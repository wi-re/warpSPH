"""Accepted Monaghan Sod stages exercise per-side pressure and conjugate work."""
from dataclasses import replace
from functools import wraps
import os,json,time
import pytest
import torch
from warpSPH.runner import run as run_case
from warpSPH.cases.compressible.sod import sodCase


@pytest.mark.parametrize('omega',[False,True])
def test_native_per_side_accepted_monaghan_stages(monkeypatch,omega):
    from warpSPH.modules.pressure.native import nt_perSide
    from warpSPH.modules.pressure.wp_perSidePressure import _PER_SIDE
    from warpSPHCore.autograd.operator_spec import launchOperator
    original=nt_perSide._launch;backend=['native'];in_step=[False];calls={'warp':[],'native':[]};peaks={'warp':0.,'native':0.}
    def selected(ctx,extras):
        out=original(ctx,extras) if backend[0]=='native' else launchOperator(_PER_SIDE,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:
            calls[backend[0]][-1]+=1;peaks[backend[0]]=max(peaks[backend[0]],max(float(z.detach().abs().max()) for z in out))
        return out
    monkeypatch.setattr(nt_perSide,'_launch',selected);monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def build(ctx):
        system=sodCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;calls[backend[0]].append(0)
            try:return step(*a,**k)
            finally:in_step[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    def configure(ctx):
        sodCase.configureScheme(ctx);ctx.schemeConfig.pressureFormulation='perSide';ctx.schemeConfig.adaptiveSupportCorrections=omega
    fixture=replace(sodCase,configureScheme=configure,buildSystem=build)
    def run(name):
        backend[0]=name
        start=time.perf_counter()
        result=run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='Monaghan',params={'adaptiveSupportScheme':'Monaghan','adaptiveSupportCorrections':omega},dim=1,nx=32,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=True,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
        elapsed=time.perf_counter()-start
        print(f'PER_SIDE_STAGE {name} omega={omega} wall_s={elapsed:.6f} wall_ms_per_step={elapsed*1000/result.nSteps:.6f}',flush=True)
        return result
    control=run('warp');native=run('native')
    print(json.dumps(dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),precision=str(native.state.state.positions.dtype),omega=omega,timings={name:dict(wall_seconds=result.wallTime,last_two_step_ms=float(result.series('stepTime_ms')[-2:].mean()),steps=result.nSteps) for name,result in [('warp',control),('native',native)]},scope='Three accepted Monaghan stages, optional Omega; dispatch observation and setup included; tiny A/B omits video'),sort_keys=True),flush=True)
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert len(calls['native'])>=3 and calls['native']==calls['warp'] and all(n>0 for n in calls['native']) and min(peaks.values())>0
    for field in ('positions','velocities','densities','pressures','internalEnergies','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field)
        assert a.isfinite().all()
        from _liu_contract import close
        close(a,b)
