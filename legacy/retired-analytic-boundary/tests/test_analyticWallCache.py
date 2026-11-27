"""The stage aggregate cache follows live support/forcing and AD lifetimes."""
from types import SimpleNamespace
import importlib
import torch


def test_stage_cache_tracks_consumed_inputs_and_new_tapes(monkeypatch):
    wall = importlib.import_module('warpSPH.modules.analyticBoundary.wallTerms')
    vertices = torch.tensor([[0.,0.],[1.,0.],[0.,1.]])
    rep = SimpleNamespace(vertices=vertices,edges=torch.tensor([[0,1],[1,2],[2,0]]),background=0)
    provider = SimpleNamespace(rigidBodies=[],scene=SimpleNamespace(bodies=[SimpleNamespace(reps=[rep])]))
    state = SimpleNamespace(positions=torch.zeros(2,2), supports=torch.ones(2))
    config = SimpleNamespace(kernel='w2')
    scheme = SimpleNamespace(fluid=SimpleNamespace(restDensity=1.), bodyForce=None)
    gravity = torch.tensor([0.,-1.])
    calls = []
    def evaluate(*args):
        calls.append(object())
        return calls[-1]
    monkeypatch.setattr(wall, '_evaluateWall', evaluate)
    def run():return wall.evaluateWall(provider,state,config,scheme,gravity)
    initial = run()
    assert run() is initial
    state.supports.mul_(.9)
    support = run()
    assert support is not initial and run() is support
    gravity.mul_(2)
    forcing = run()
    assert forcing is not support
    vertices.add_(.03)
    geometry = run()
    assert geometry is not forcing and run() is geometry
    rep.lo,rep.hi=torch.zeros(2),torch.ones(2)
    box=run()
    rep.hi.add_(.01)
    assert run() is not box
    rep.lo.requires_grad_()
    assert run() is not run() and provider._wallCache is None
    rep.lo.requires_grad_(False)
    with torch.autograd.forward_ad.dual_level():
        rep.hi=torch.autograd.forward_ad.make_dual(rep.hi,torch.ones_like(rep.hi))
        assert run() is not run() and provider._wallCache is None
    vertices.requires_grad_()
    assert run() is not run()
    vertices.requires_grad_(False)
    state.positions.requires_grad_()
    assert run() is not run()
    assert provider._wallCache is None
    state.positions.requires_grad_(False)
    run()
    with torch.autograd.forward_ad.dual_level():
        state.supports = torch.autograd.forward_ad.make_dual(state.supports,torch.ones_like(state.supports))
        assert run() is not run()
        assert provider._wallCache is None


def test_cache_owns_tensor_identity_inputs(monkeypatch):
    import gc
    import weakref
    wall=importlib.import_module('warpSPH.modules.analyticBoundary.wallTerms')
    provider=SimpleNamespace(rigidBodies=[],scene=SimpleNamespace(bodies=[]))
    state=SimpleNamespace(positions=torch.zeros(2,2),supports=torch.ones(2))
    config=SimpleNamespace(kernel='w2')
    scheme=SimpleNamespace(fluid=SimpleNamespace(restDensity=1.),bodyForce=None)
    monkeypatch.setattr(wall,'_evaluateWall',lambda *args:object())
    gravity=torch.tensor([0.,-1.]);reference=weakref.ref(gravity)
    result=wall.evaluateWall(provider,state,config,scheme,gravity)
    del gravity
    gc.collect()
    # Identity tokens are only safe while their input objects remain alive.
    assert reference() is not None
    changed=torch.tensor([0.,-2.])
    assert wall.evaluateWall(provider,state,config,scheme,changed) is not result
    gc.collect()
    assert reference() is None
