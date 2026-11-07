"""Accepted Sod stages isolate native CompSPH standalone heating substituted for the gather predictor."""
from dataclasses import replace
from functools import wraps
import os
import torch
from warpSPH.runner import run as run_case
from warpSPH.cases.compressible.sod import sodCase


def test_native_comp_heating_substituted_predictor_accepted_sod_stages(monkeypatch):
    from warpSPH.modules.compSPH.native import nt_comp
    from warpSPH.modules.compSPH.dudt import _COMPSPH_DUDT
    from warpSPHCore import SupportScheme
    from warpSPHCore.autograd.operator_spec import launchOperator
    original=nt_comp._force;backend=['native'];in_step=[False];calls={'warp':[],'native':[]};peaks={'warp':0.,'native':0.}
    def selected(ctx,extras):
        out=original(ctx,extras)
        if extras.get('calculateDudt',False):
            gather=replace(ctx,properties=replace(ctx.properties,supportMode=SupportScheme.Gather))
            heat=nt_comp._heating(gather,extras) if backend[0]=='native' else launchOperator(_COMPSPH_DUDT,gather,**{k:v for k,v in extras.items() if k in {spec.name for spec in _COMPSPH_DUDT.extras}})
            out=(*out[:3],heat)
        if in_step[0]:
            calls[backend[0]][-1]+=1;peaks[backend[0]]=max(peaks[backend[0]],float(out[3].detach().abs().max()))
        return out
    monkeypatch.setattr(nt_comp,'_force',selected);monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def build(ctx):
        system=sodCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;calls[backend[0]].append(0)
            try:return step(*a,**k)
            finally:in_step[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    def configure(ctx):
        sodCase.configureScheme(ctx);ctx.schemeConfig.diffusionParams.C_l=.8
    fixture=replace(sodCase,configureScheme=configure,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='CompSPH',dim=1,nx=32,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert len(calls['native'])>=3 and calls['native']==calls['warp'] and all(n>0 for n in calls['native']) and min(peaks.values())>0
    for field in ('positions','velocities','densities','pressures','internalEnergies','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field)
        assert a.isfinite().all()
        torch.testing.assert_close(a,b,rtol=7e-5 if a.dtype==torch.float32 else 3e-9,atol=5e-6 if a.dtype==torch.float32 else 3e-10)
