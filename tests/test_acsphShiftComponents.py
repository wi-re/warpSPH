"""Displacement-only ablations retain collision, gradients and field transport."""
import torch
from warpSPH.modules.artificialCompressible.dyngpusphShifting import shift_and_remap
from test_acsphReferenceCounting import pair


def test_disabling_cohesion_does_not_change_measured_gradients_or_surface_average():
    state,config,kwargs=pair();state.velocities.zero_()
    kwargs.update(lambdas=torch.tensor([.7,.8]),edges=torch.tensor([0.,1.]),normals=torch.tensor([[1.,0.],[1.,0.]]))
    source=shift_and_remap(state,config,cohesion_angles=True,**kwargs)
    off=shift_and_remap(state,config,cohesion_angles=True,cohesion_term=False,**kwargs)
    assert source[0][0].norm()>0 and off[0][0].norm()==0
    for i in (4,5,6,7):assert torch.equal(source[i],off[i])
    assert not torch.equal(source[2],off[2])


def test_disabling_regularization_preserves_the_existing_gradient_diagnostics():
    state,config,kwargs=pair()
    source=shift_and_remap(state,config,**kwargs)
    off=shift_and_remap(state,config,regularization_term=False,**kwargs)
    assert source[0].norm()>0 and off[0].norm()==0
    for i in (4,5,6,7):assert torch.equal(source[i],off[i])


def test_component_controls_keep_collision_and_enabled_default_exact():
    for wall in (False,True):
        state,config,kwargs=pair(wall=wall)
        source=shift_and_remap(state,config,**kwargs)
        enabled=shift_and_remap(state,config,cohesion_term=True,regularization_term=True,**kwargs)
        assert all(torch.equal(a,b) for a,b in zip(source,enabled))
        if wall:
            disabled=shift_and_remap(state,config,cohesion_term=False,regularization_term=False,**kwargs)
            assert disabled[0].norm()>0
            assert all(torch.equal(a,b) for a,b in zip(source,disabled))
