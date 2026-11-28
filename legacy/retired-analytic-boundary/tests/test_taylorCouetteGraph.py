from dataclasses import replace

import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA graph runtime')


def test_pipelined_host_timestep_couette_matches_sequential_outputs():
    pytest.importorskip('warpSPHBoundaries')
    from warpSPH.cases.boundaries.taylorCouette import taylorCouetteCase
    from warpSPH.runner import run
    def timestep(ctx,system):return float(ctx.config.dt)
    case=replace(taylorCouetteCase,timestep=timestep)
    options=dict(scheme='deltaSPH',device='cuda',nx=32,n_h=4.,nSteps=40,
        params=dict(shifting=False,alpha=.0185*8*2.8213846683502197/(10*4/32),nuReference=.0185),
        plot=False,store=False,quiet=True,progress=False,cudaGraph=True)
    sequential=run(case,**options,pipelineOutputs=False)
    pipelined=run(case,**options,pipelineOutputs=True)
    assert pipelined.nSteps==sequential.nSteps==40
    assert not pipelined.diverged
    assert pipelined.ctx.scratch['stepGraph'].captures==0  # host-float dt uses the eager whole-step route
    assert pipelined.ctx.schemeConfig._rhsGraph.replays>0
    assert pipelined.ctx.schemeConfig._rhsGraph.disabled is None
    for name in ('positions','velocities','densities','pressures','supports'):
        torch.testing.assert_close(getattr(pipelined.state.state,name),getattr(sequential.state.state,name),rtol=0,atol=0,msg=name)
    for a,b in zip(sequential.trajectory,pipelined.trajectory):
        for name in ('t','profileAmplitude'):
            if name in a:assert a[name]==b[name],(name,a['step'],a[name],b[name])
        if 'torqueInner' in a:
            # Existing analyticGraph contract: the booked load reduction uses
            # FP64 atomics, so its series has a 1e-12 relative tolerance.
            assert b['torqueInner']==pytest.approx(a['torqueInner'],rel=1e-12,abs=0.)
