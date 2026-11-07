"""Accepted Inutsuka Sod stages isolate Gaussian density/gradient dispatch."""
from dataclasses import replace
from functools import wraps
import os
import torch
from warpSPH.runner import run as run_case
from warpSPH.cases.compressible.sod import sodCase


def test_native_gaussian_density_accepted_inutsuka_sod_stages(monkeypatch):
    from warpSPH.modules.godunov.native import nt_godunov
    from warpSPH.modules.godunov.wp_inutsuka import _GAUSS_DENSITY
    from warpSPHCore.autograd.operator_spec import launchOperator
    original=nt_godunov._launch;backend=['native'];in_step=[False];calls={'warp':[],'native':[]};peaks={'warp':0.,'native':0.}
    def selected(ctx,extras,mode=0):
        if mode!=0:return original(ctx,extras,mode)
        out=original(ctx,extras,0) if backend[0]=='native' else launchOperator(_GAUSS_DENSITY,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:
            calls[backend[0]][-1]+=1;peaks[backend[0]]=max(peaks[backend[0]],float(out[0].abs().max()))
        return out
    monkeypatch.setattr(nt_godunov,'_launch',selected);monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def build(ctx):
        system=sodCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;calls[backend[0]].append(0)
            try:return step(*a,**k)
            finally:in_step[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    fixture=replace(sodCase,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='InutsukaGSPH',dim=1,nx=32,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert len(calls['native'])>=3 and calls['native']==calls['warp'] and all(n>0 for n in calls['native']) and min(peaks.values())>0
    for field in ('positions','velocities','densities','pressures','internalEnergies','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field)
        assert a.isfinite().all()
        torch.testing.assert_close(a,b,rtol=7e-5 if a.dtype==torch.float32 else 3e-9,atol=5e-6 if a.dtype==torch.float32 else 3e-10)
