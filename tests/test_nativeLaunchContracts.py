"""Current-stream and graph replay for the remaining native row families."""
import os
import pytest,torch
from dataclasses import replace
from test_nativeBoundaryOperators import calls as boundary_calls
from test_nativeUtilityOperators import calls as utility_calls
from test_nativeArtificialCompressibleOperators import prepare,generic
from warpSPH.enumTypes import PressureForceScheme
from warpSPHCore import Corrections

pytestmark=pytest.mark.skipif(os.environ.get('WARPSPH_TEST_DEVICE')!='cuda',reason='CUDA launch contract')


def test_remaining_native_row_calls_use_current_stream_and_replay_current_inputs(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx,e,cfg=prepare(2);ctx=replace(ctx,corrections=Corrections());q=ctx.query
    def calls():
        return (*generic(ctx,e,cfg,PressureForceScheme.Antuono),*boundary_calls(ctx,e),*utility_calls(ctx,e['queryVelocities']))
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):calls()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):captured=calls()
        # Change authoritative fields after capture; topology stays fixed.
        q.pressures.add_(.2);q.velocities.mul_(1.1);q.positions.add_(.001)
        graph.replay();expected=calls()
        for a,b in zip(captured,expected):torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-5)
    torch.cuda.current_stream().wait_stream(stream)
