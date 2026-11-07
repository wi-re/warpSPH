"""Qualified dense tensor selection inside actual corrected PESPH stages."""
from dataclasses import replace
from functools import wraps
import os
import torch
from warpSPH.runner import RunConfiguration
from warpSPH.cases.compressible.sod import sodCase


def test_native_pinv_dispatch_in_accepted_pesph_stages(monkeypatch):
    import warpSPH.linalg as frontend_linalg
    from warpSPH.modules.reconstruction import gradient
    from warpSPHCore.linalg import wp_pinv
    from warpSPHCore.native import _build
    original=gradient.applyPinv
    assert original is frontend_linalg.applyPinv
    assert original.__module__=='warpSPHCore.linalg.pinv'
    extension=_build.build();backend=['native'];inside=[False];scope=[False];calls={'native':[],'warp':[]};compiled={'native':0,'warp':0}
    class Observed:
        def __getattr__(self,name):return getattr(extension,name)
        def small_inverse(self,*args):
            if inside[0] and scope[0]:compiled[backend[0]]+=1
            return extension.small_inverse(*args)
    monkeypatch.setattr(_build,'build',lambda:Observed())
    def selected(*args,**kwargs):
        if inside[0]:calls[backend[0]][-1]+=1
        scope[0]=True
        try:return original(*args,**kwargs) if backend[0]=='native' else wp_pinv.applyPinv(*args,**kwargs)
        finally:scope[0]=False
    monkeypatch.setattr(gradient,'applyPinv',selected);monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def build(ctx):
        system=sodCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*args,**kwargs):
            inside[0]=True;calls[backend[0]].append(0)
            try:return step(*args,**kwargs)
            finally:inside[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    fixture=replace(sodCase,buildSystem=build)
    def run(name):
        backend[0]=name
        return RunConfiguration('sod',simulation=dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),dim=1,nx=64,nSteps=3,maxDt=.0001,tLimit=.002,plot=False,video=False,store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False),solver=dict(scheme='PESPH',variant='PressureEntropy',dissipation=True,entropyHeating='NonlocalThermal',entropyInitialization='ThermalEnergy',diffusionParams=dict(velocityPairPolicy='MonotoneLimited',correctReconstructionGradient=True))).run(fixture)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert len(calls['native'])>=3 and calls['native']==calls['warp'] and all(n>0 for n in calls['native'])
    assert compiled['native']==sum(calls['native']) and compiled['warp']==0
    for field in ('positions','velocities','densities','pressures','internalEnergies','supports','alphas'):
        x,y=getattr(native.state.state,field),getattr(control.state.state,field)
        assert x.isfinite().all()
        torch.testing.assert_close(x,y,rtol=4e-5 if x.dtype==torch.float32 else 3e-9,atol=4e-6 if x.dtype==torch.float32 else 3e-10)
