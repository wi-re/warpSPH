"""Curl dispatch inside accepted Monaghan Gresho stages."""
from dataclasses import replace
from functools import wraps
import os
import pytest
import torch
from warpSPH.runner import RunConfiguration
from warpSPH.cases.compressible.greshoVortex import greshoVortexCase
from warpSPHCore._backend import OPERATORS
from warpSPHCore.enumTypes import WarpOperation

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native core selection required')


def test_native_curl_accepted_balsara_gresho_steps(monkeypatch):
    import warpSPHCore.coreOperations.native.nt_corrected as corrected
    original=corrected.compute
    backend=['native'];in_step=[False];calls={'native':0,'warp':0};peaks={'native':0.,'warp':0.}
    def selected(q,r,d,p,adj,qvalue,rvalue,qvolume=None,rvolume=None,crk=None,gh=None,renorm=None,**kw):
        if p.operation!=WarpOperation.Curl:
            return original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        if backend[0]=='native':
            result=original(q,r,d,p,adj,qvalue,rvalue,qvolume,rvolume,crk,gh,renorm,**kw)
        else:
            from warpSPHCore.coreOperations.native.wp_curl import _computeSPHCurl_stateBackend
            result=_computeSPHCurl_stateBackend(q,r,d,p,adj,qvalue,rvalue,
                queryVolumes=qvolume,referenceVolumes=rvolume,crkState=crk,
                gradHState=gh,renormalizationState=renorm)
        if in_step[0]:
            calls[backend[0]]+=1
            peaks[backend[0]]=max(peaks[backend[0]],float(result.detach().abs().max()))
        return result
    monkeypatch.setattr(corrected,'compute',selected)
    def build(ctx):
        system=greshoVortexCase.buildSystem(ctx);step=ctx.stepFunction
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True
            try:return step(*a,**k)
            finally:in_step[0]=False
        ctx.bundle=replace(ctx.bundle,stepFunction=observed)
        return system
    fixture=replace(greshoVortexCase,buildSystem=build)
    def run(name):
        backend[0]=name
        config=RunConfiguration('gresho',simulation=dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),
            dim=2,nx=12,nSteps=3,maxDt=.0001,tLimit=.002,plot=False,video=False,
            store=False,progress=False,show=False,quiet=True),solver=dict(scheme='Monaghan'),params=dict(viscositySwitch='Balsara1995'))
        return config.run(fixture)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3
    assert not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp']
    assert peaks['native']>1 and peaks['warp']>1
    for field in ('positions','velocities','internalEnergies','densities','supports','alphas'):
        expected=getattr(control.state.state,field);actual=getattr(native.state.state,field)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=4e-5 if actual.dtype==torch.float32 else 3e-9,
                                   atol=4e-6 if actual.dtype==torch.float32 else 3e-10)
