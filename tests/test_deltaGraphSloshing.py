"""The delta-SPH CUDA-graph right-hand side follows a per-step change of the gravity direction (sloshingTank rolls gravity in the tank frame from a `postStep`
hook). It used to replace the direction tensor every step while the graph kept replaying the one it captured: graph and eager runs of the same tank differed
by up to 98 % in velocity (a latent bug since the graph path was added; it also made the results depend on the allocator layout)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs')

from warpSPH.cases import importAll
from warpSPH.runner import run
from warpSPH.runner.case import getCase
from warpSPH.schemes.weaklyCompressible.graphRoute import liveConfigKey

importAll()


def _final(cudaGraph, steps, case='sloshingTank'):
    r = run(getCase(case), quiet=True, progress=False, nSteps=steps, scheme='deltaSPH', plot=False, video=False, cudaGraph=cudaGraph)
    s = r.state.state
    return r, {n: getattr(s, n).detach().cpu() for n in ('positions', 'velocities', 'densities')}


def test_graphedSloshingTankIsTheEagerTank():
    control, eager = _final(False, 12)
    r, graphed = _final(True, 12)
    # The whole step replays from one graph (its time is a static device
    # input), so every step after the first is a replay, without recapture.
    step = r.ctx.scratch.get('stepGraph')
    assert step is not None and step.disabled is None and step.replays == 11 and step.captures == 1
    assert r.ctx.schemeConfig._rhsGraph.disabled is None
    for result in (control, r):
        assert result.state.t.ndim == 0
        assert result.state.t.dtype == result.state.state.positions.dtype
        assert result.state.t.device == result.state.state.positions.device
    times = r.series('t').tolist()
    assert len(times) == 13 and all(later > earlier for earlier, later in zip(times, times[1:]))
    assert times == control.series('t').tolist()
    for name, a in eager.items():
        assert torch.equal(a, graphed[name]), name


def test_driven_square_replays_whole_steps_and_matches_eager_motion():
    control, eager = _final(False, 8, 'drivenSquare')
    result, graphed = _final(True, 8, 'drivenSquare')
    step = result.ctx.scratch['stepGraph']
    assert step.disabled is None and step.replays == 7
    assert not control.diverged and not result.diverged
    assert result.series('t').tolist() == control.series('t').tolist()
    for name, value in eager.items():
        assert torch.equal(graphed[name], value), name
    for body, reference in zip(result.ctx.schemeConfig.rigidBodies, control.ctx.schemeConfig.rigidBodies, strict=True):
        for name in ('centerOfMass', 'orientation', 'linearVelocity', 'angularVelocity'):
            assert torch.equal(getattr(body, name), getattr(reference, name)), name


def test_liveConfigKeyIsTheDirectionAddress():
    class G: pass
    class C: gravityConfig = G()
    C.gravityConfig.direction = torch.tensor([0.0, -1.0], device='cuda')
    key = liveConfigKey(C)
    assert key == C.gravityConfig.direction.data_ptr()
    C.gravityConfig.direction.copy_(torch.tensor([1.0, 0.0], device='cuda'))          # in place: same key, no recapture
    assert liveConfigKey(C) == key
    C.gravityConfig.direction = torch.tensor([1.0, 0.0], device='cuda')               # replaced: a new address (new capture)
    assert liveConfigKey(C) != key
    C.gravityConfig.direction = [0.0, -1.0]                                            # a constant list: nothing to track
    assert liveConfigKey(C) is None
