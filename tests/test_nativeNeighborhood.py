"""Native neighborhood selection preserves accepted-stage and restart contracts."""
from dataclasses import replace
from functools import wraps
import os
import pytest
import torch
import warp as wp
from warpSPH.runner import RunConfiguration
from warpSPHCore._backend import OPERATORS
from warpSPH.native import backend
from warpSPH.configurations import neighborSearchBackend
from warpSPHCore import SupportScheme
from warpSPHCore.radiusSearch import buildChunkedVerletList, RowChunkPolicy

pytestmark = pytest.mark.skipif(OPERATORS!='native' or backend()!='native',reason='explicit native core and frontend required')


def configuration(scheme,steps=3,resume=None,graph=False):
    wc=scheme in ('deltaSPH','sun2017DeltaSPH')
    simulation=dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),nx=12,nSteps=steps,
        maxDt=.0001,neighborBackend='native',execution='graph' if graph else 'eager',
        plot=False,video=False,store=False,show=False,quiet=True,progress=False,
        **(dict(resumeFrom=str(resume)) if resume else {}))
    params=dict(shuffleIters=3,shuffleSeed=413,jitter=.01,initialPressure=True,machTarget=.1,referenceVelocity=1.) if wc else dict(relaxSteps=0,jitter=0.)
    return RunConfiguration('tgv-wc' if wc else 'tgv',simulation=simulation,params=params,solver=dict(scheme=scheme))


def case_for(scheme,rows,monkeypatch):
    from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase
    from warpSPH.cases.periodic.tgv import tgvCase
    base=tgvWeaklyCompressibleCase if scheme in ('deltaSPH','sun2017DeltaSPH') else tgvCase
    def build(ctx):
        def factory(state,cfg):
            return buildChunkedVerletList(state,cfg.domain,policy=RowChunkPolicy(edgeBudget=8192,maxRows=rows,bytesPerEdge=16),
                supportMode=SupportScheme.SuperSymmetric,verletScale=cfg.verletScale,backend=neighborSearchBackend(cfg))
        system=base.buildSystem(ctx,**(dict(neighborhoodFactory=factory) if rows else {}))
        step=ctx.stepFunction
        @wraps(step)
        def observed(system,*args,**kwargs):
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',lambda *a,**k:pytest.fail('native periodic RHS launched Warp'))
                result=step(system,*args,**kwargs)
                assert system.adjacency.searchBackend=='native'
                return result
        ctx.bundle=replace(ctx.bundle,stepFunction=observed)
        return system
    return replace(base,buildSystem=build)


def equal(a,b):
    assert not a.diverged and not b.diverged and float(a.state.t)==float(b.state.t)
    for k,v in vars(a.state.state).items():
        if isinstance(v,torch.Tensor):torch.testing.assert_close(getattr(b.state.state,k),v,rtol=0,atol=0,msg=k)


@pytest.mark.parametrize('scheme',['deltaSPH','sun2017DeltaSPH','dfsph'])
def test_native_search_flat_chunks_and_restart(tmp_path,monkeypatch,scheme):
    flat=configuration(scheme).run(case_for(scheme,0,monkeypatch))
    chunks=configuration(scheme).run(case_for(scheme,36,monkeypatch))
    equal(flat,chunks)
    from warpSPH.io.chunkCheckpoint import writeChunkedCheckpoint
    first=configuration(scheme,steps=1).run(case_for(scheme,36,monkeypatch))
    path=writeChunkedCheckpoint(tmp_path/'state.h5',first.ctx,first.state)
    resumed=configuration(scheme,steps=2,resume=path).run(case_for(scheme,72,monkeypatch))
    equal(chunks,resumed)


def test_native_neighborhood_whole_step_graph(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    cfg=configuration('sun2017DeltaSPH',graph=True)
    cfg.simulation['device']='cuda'
    result=cfg.run(case_for('sun2017DeltaSPH',0,monkeypatch))
    assert not result.diverged
    assert result.ctx.scratch['execution']=='graph'
    assert result.ctx.scratch.get('stepGraph') is not None
    eager=configuration('sun2017DeltaSPH')
    eager.simulation['device']='cuda'
    equal(eager.run(case_for('sun2017DeltaSPH',0,monkeypatch)),result)
