"""All surface hosts retain the reference normalization coefficient domain."""
from dataclasses import replace
from importlib import import_module
import pytest,torch
import warpSPHCore as sph
from _liu_contract import close
OWNERS=('cover','nearest','barecasco','dilate','cone','maronne')
MODULES={'cover':'test_nativeSurfaceCoverAD','nearest':'test_nativeSurfaceNearestAD','barecasco':'test_nativeBarecascoNormalAD','dilate':'test_nativeSurfaceDilateAD'}


def case(owner):
    if owner in ('cone','maronne'):return import_module('test_nativeSurfaceCountsAD').case(owner)
    return import_module(MODULES[owner]).case(2)


def coefficient(monkeypatch,value):
    for module in ('warpSPHCore.util.latticeDensity','warpSPHCore.autograd.arg_extract'):
        monkeypatch.setattr(import_module(module),'latticeDensityFactor',lambda *a,**k:value)


@pytest.mark.parametrize('owner',OWNERS)
@pytest.mark.parametrize('factor',[0.,float('nan'),float('inf')],ids=['zero','nan','inf'])
def test_invalid_coefficient_rejection_matches_warp(owner,factor,monkeypatch):
    ctx,v,states,run=case(owner);coefficient(monkeypatch,factor)
    p=replace(ctx.properties,calibrateNormalization=True,n_h=1.31)
    for backend in ('native','warp'):
        with pytest.raises(ValueError,match='finite and positive'):run(v,backend=backend,properties=p)


@pytest.mark.parametrize('owner',OWNERS)
def test_actual_singular_viscosity_lattice_is_rejected(owner):
    ctx,v,states,run=case(owner);p=replace(ctx.properties,kernel=sph.KernelFunctions.ViscosityKernel,calibrateNormalization=True,n_h=1.31)
    for backend in ('native','warp'):
        with pytest.raises(ValueError,match='finite and positive'):run(v,backend=backend,properties=p)


def outputs(y):return y if isinstance(y,tuple) else (y,)


def bars(y,v,weighted):
    live=[x for x in outputs(y) if x.requires_grad]
    seed=[torch.linspace(.2,.9,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in live]
    return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(live,v,seed,allow_unused=True)))


@pytest.mark.parametrize('owner',OWNERS)
def test_valid_coefficient_primal_reverse_and_jvp_unchanged(owner,monkeypatch):
    ctx,v,states,run=case(owner);coefficient(monkeypatch,1.37);p=replace(ctx.properties,calibrateNormalization=True,n_h=1.31)
    for weighted in (False,True):
        a,b=run(v,properties=p),run(v,backend='warp',properties=p)
        for x,y in zip(outputs(a),outputs(b)):close(x,y)
        ga,gb=bars(a,v,weighted),bars(b,v,weighted)
        for x,y in zip(ga,gb):close(x,y)
        assert all(torch.isfinite(x).all() for x in ga)
        t=tuple(x.detach().cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():
            dual=tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t))
            j=[torch.autograd.forward_ad.unpack_dual(x).tangent for x in outputs(run(dual,properties=p))]
        seed=[torch.linspace(.2,.9,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in outputs(a)]
        close(sum((d*s).sum() for d,s in zip(j,seed) if d is not None),sum((g*d).sum() for g,d in zip(ga,t)))
