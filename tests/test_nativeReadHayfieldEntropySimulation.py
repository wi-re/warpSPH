"""Accepted Read-Hayfield Sod stages exercise the native entropy dissipation consumer."""
from dataclasses import replace
from functools import wraps
import os
import torch
from warpSPH.runner import run as run_case
from warpSPH.cases.compressible.sod import sodCase


def test_native_rhentropy_accepted_read_sod_stages(monkeypatch):
    from warpSPH.modules.shockCapturing.native import nt_shock
    from warpSPH.modules.shockCapturing.ReadHayfield2012.kernels import _RH_ENTROPY
    from warpSPH.enumTypes import ViscositySwitch
    from warpSPHCore.autograd.operator_spec import launchOperator
    original=nt_shock._entropy;backend=['native'];in_step=[False];calls={'warp':[],'native':[]};peaks={'warp':0.,'native':0.}
    def selected(ctx,extras):
        out=original(ctx,extras) if backend[0]=='native' else launchOperator(_RH_ENTROPY,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:
            calls[backend[0]][-1]+=1;peaks[backend[0]]=max(peaks[backend[0]],float(out.abs().max()))
        return out
    monkeypatch.setattr(nt_shock,'_entropy',selected);monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def build(ctx):
        system=sodCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;calls[backend[0]].append(0)
            try:return step(*a,**k)
            finally:in_step[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    def configure(ctx):
        sodCase.configureScheme(ctx);ctx.schemeConfig.viscositySwitchParams.scheme=ViscositySwitch.ReadHayfield2012
    fixture=replace(sodCase,configureScheme=configure,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='Monaghan',dim=1,nx=32,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert len(calls['native'])>=3 and calls['native']==calls['warp'] and all(n>0 for n in calls['native']) and min(peaks.values())>0
    for field in ('positions','velocities','densities','pressures','internalEnergies','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field)
        assert a.isfinite().all()
        torch.testing.assert_close(a,b,rtol=7e-5 if a.dtype==torch.float32 else 3e-9,atol=5e-6 if a.dtype==torch.float32 else 3e-10)
