"""Density position block in accepted steps with the automatic implicit shifter."""
from dataclasses import replace
import os
import pytest
import torch
from warpSPH.runner import RunConfiguration
from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase
from warpSPH.configurations.moduleConfigurations.shifting import ShiftingScheme,ShiftingImplicitOperator,ShiftingImplicitSolver
from warpSPHCore._backend import OPERATORS

pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native core selection required')


def test_native_density_block_accepted_automatic_shifting_steps(monkeypatch):
    import warpSPHCore.coreOperations.native.nt_density_hvp as owner
    import warpSPH.modules.shifting.wrapper as shifting
    from warpSPH.modules.shifting.implicitShiftingAutomatic import computeImplicitShiftAutomatic
    original=owner.computeSPHDensityPositionHVP
    backend=['native'];inside=[False];calls={'native':0,'warp':0};peaks={'native':0.,'warp':0.}
    stage_calls={'native':[],'warp':[]}
    def selected(*args,**kwargs):
        if backend[0]=='native':value=original(*args,**kwargs)
        else:
            from warpSPHCore.coreOperations.wp_densityHVP import computeSPHDensityPositionHVP
            assert kwargs.pop('_rowStart',0)==0
            value=computeSPHDensityPositionHVP(*args,**kwargs)
        if inside[0]:
            calls[backend[0]]+=1
            peaks[backend[0]]=max(peaks[backend[0]],float(value.detach().abs().max()))
        return value
    monkeypatch.setattr(owner,'computeSPHDensityPositionHVP',selected)
    def automatic(*args,**kwargs):
        before=calls[backend[0]];inside[0]=True
        try:return computeImplicitShiftAutomatic(*args,**kwargs)
        finally:
            inside[0]=False;stage_calls[backend[0]].append(calls[backend[0]]-before)
    # This maintained drop-in shifter consumes the core block for its Newton
    # matvec and Jacobi diagonal, instead of assembling pair Hessians by hand.
    monkeypatch.setattr(shifting,'computeImplicitShift',automatic)
    def configure(ctx):
        tgvWeaklyCompressibleCase.configureScheme(ctx)
        shift=ctx.schemeConfig.shiftProperties
        shift.active=True;shift.scheme=ShiftingScheme.implicit
        shift.implicitOperator=ShiftingImplicitOperator.exactHessian
        shift.implicitSolver=ShiftingImplicitSolver.gmres
        shift.implicitMaxSolverIter=4;shift.implicitTolerance=0.;shift.implicitRelativeTolerance=0.
        shift.implicitRelaxation=.02
        ctx.schemeConfig.surfaceDetectionConfig.active=False
    def build(ctx):
        system=tgvWeaklyCompressibleCase.buildSystem(ctx)
        with torch.no_grad():
            x=system.state.positions
            x.add_(.001*ctx.config.dx*torch.arange(x.numel(),device=x.device,dtype=x.dtype).reshape_as(x).sin())
        return system
    fixture=replace(tgvWeaklyCompressibleCase,configureScheme=configure,buildSystem=build)
    def run(name):
        backend[0]=name
        config=RunConfiguration('tgv-wc',simulation=dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),
            dim=2,nx=8,nSteps=3,maxDt=.0001,tLimit=.002,plot=False,video=False,
            store=False,progress=False,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False),
            solver=dict(scheme='sun2017DeltaSPH'),params=dict(shuffleIters=0))
        return config.run(fixture)
    control=run('warp');native=run('native')
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert len(stage_calls['native'])==len(stage_calls['warp'])==3
    assert all(n>0 for n in stage_calls['native']+stage_calls['warp'])
    assert peaks['native']>1e-6 and peaks['warp']>1e-6
    for field in ('positions','velocities','pressures','densities','supports'):
        actual=getattr(native.state.state,field);expected=getattr(control.state.state,field)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=4e-5 if actual.dtype==torch.float32 else 3e-9,
            atol=4e-6 if actual.dtype==torch.float32 else 3e-10)
