"""Periodic branch dependencies through actual native operator entrypoints.

An unwrapped pair never reads bounds in Warp's displacement expression. NaN
cotangents must not create that missing dependency, nor may NaN bound directions
pollute a finite native JVP. Wrapped pairs retain their real bounds products.
"""
from dataclasses import replace
from importlib import import_module
import os
import pytest
import torch
import warpSPHCore as sph
from _liu_contract import close

LEGACY = ('owen_moments','omega','crk_force','crk_work','material_density1','material_density2')
OWNERS = (
    'liu','mdbc','phi','vsig','rh_vmax','rh_entropy','delta_density',
    'delta_viscosity','dissipation_viscosity','conduction','heating','comp_force','comp_heating','comp_work',
    'gaussian_density','inutsuka','gsph','pesph_sums','pesph_force',
    'surface_cover','surface_nearest','barecasco',
)
MODULES = dict(zip(OWNERS, (
    '_liu_contract','_mdbc_contract','test_nativeReconstructionPhi',
    'test_nativeVsigContract','test_nativeVsigContract','test_nativeReadHayfieldEntropy',
    'test_nativeDeltaDensityAD','test_nativeDeltaViscosityAD','test_nativeDissipationViscosityAD','test_nativeConductivityAD','test_nativeHeatingAD',
    'test_nativeCompForceAD','test_nativeCompHeatingAD','test_nativeCompWorkAD',
    'test_nativeGaussianDensityAD','test_nativeInutsukaAD','test_nativeGodunovAD',
    'test_nativePesphSumsAD','test_nativePesphForceAD','test_nativeSurfaceCoverAD',
    'test_nativeSurfaceNearestAD','test_nativeBarecascoNormalAD',
)))


def legacy_fixture(owner):
    if owner.startswith('crk_'):
        from test_nativeCRKAD import problem,packed
        work=owner=='crk_work';ctx,e=problem(2,work=work)
        e['retainPairs']=False
        v,functions,_=packed(ctx,e,work)
        def run(values,backend='native'):
            y=functions(backend)(*values)
            return y if work else (y[0],y[3])
    elif owner.startswith('material_density'):
        from test_nativeCRKDensityAD import fixture as density_fixture,call
        ctx,ids,values=density_fixture(2);ids.zero_()
        v=tuple(x.detach().clone().requires_grad_() for x in values)
        policy=int(owner[-1])
        run=lambda values,backend='native':call(ctx,ids,policy,backend,*values)
        return ctx.domain,ctx.adjacency,v,run,(0,1,2,3,9,10)
    else:
        from types import SimpleNamespace
        from test_nativeSupportOperators import fixture as support_fixture
        from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
        from warpSPH.modules.adaptiveSupport.wp_omega import computeOmegaWarp
        q,r,d,a=support_fixture(2)
        ctx=SimpleNamespace(domain=d,adjacency=a)
        props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,operationMode=sph.OperationDirection.TrueAllToToAll)
        v=tuple(x.detach().clone().requires_grad_() for x in (q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,d.min,d.max))
        operation=computeOmegaWarp if owner=='omega' else computePsi0Warp
        def run(values,backend='native'):
            query=replace(q,positions=values[0],supports=values[2],masses=values[4],densities=values[6])
            ref=replace(r,positions=values[1],supports=values[3],masses=values[5],densities=values[7])
            prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
            try:return operation(query,props,replace(d,min=values[8],max=values[9]),adjacency=a,referenceParticles=ref)
            finally:
                if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
                else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx.domain,ctx.adjacency,v,run,(0,1,2,3,8,9)


def fixture(owner, wrapped=False):
    if owner in LEGACY:
        d,a,v,run,(qx,rx,h,rh,lo,hi)=legacy_fixture(owner)
    else:
        module=import_module(MODULES[owner]);kwargs={}
        if owner=='rh_vmax':kwargs['maximum']=True
        if owner=='gsph':kwargs['distinct']=True
        data=module.case(2,**kwargs)
        if owner in ('liu','mdbc'):
            q,r,d,p,a,v,base=data
            run=lambda values,backend='native':base(values,backend=backend)
            qx,rx,h,rh,lo,hi=0,1,2,3,8,9
        elif owner=='phi':
            ctx,p,v,state,base=data;d=ctx.domain;a=ctx.adjacency
            run=lambda values,backend='native':base(values) if backend=='native' else module.taped(values,ctx,p)
            qx,rx,h,rh,lo,hi=0,0,1,1,4,5
        elif owner=='gsph':
            ctx,p,v,run=data;d=ctx.domain;a=ctx.adjacency
            qx,rx,h,rh,lo,hi=0,11,1,12,9,10
        else:
            if owner=='inutsuka':ctx,p,v,run=data
            elif owner in ('pesph_sums','pesph_force'):ctx,v,run=data
            else:ctx,v,states,run=data
            d=ctx.domain;a=ctx.adjacency
            lo,hi=(12,13) if owner in ('vsig','rh_vmax','rh_entropy','delta_density','delta_viscosity','dissipation_viscosity','conduction','heating','comp_force','comp_heating','comp_work') else (8,9)
            qx,rx,h,rh=0,1,2,3
    with torch.no_grad():
        d.periodic.fill_(True);v[lo].zero_();v[hi].fill_(1)
        v[rx].fill_(.1);v[qx].fill_(.2)
        if rx==qx:v[rx][1:].fill_(.1)
        v[h].fill_(1);v[rh].fill_(1)
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[int(a.edgeOffsets[0])]=1
        if owner=='surface_nearest':v[19].zero_();v[20].fill_(1)
        if owner in ('vsig','rh_vmax'):v[8].zero_();v[9].zero_()
        if wrapped:v[qx][0].add_(2)
    if owner=='comp_force':
        base=run
        run=lambda values,backend='native':base(values,backend=backend,retain=False)
    return v,run,(lo,hi),(qx,rx)


def outputs(value):return (value,) if isinstance(value,torch.Tensor) else tuple(value)


def bars(y,v,seed):
    live=[(x,b) for x,b in zip(y,seed) if x.requires_grad]
    g=torch.autograd.grad(tuple(x for x,b in live),v,tuple(b for x,b in live),allow_unused=True)
    return tuple(torch.zeros_like(x) if b is None else b for x,b in zip(v,g))


def jvp(v,run,t):
    with torch.autograd.forward_ad.dual_level():
        y=outputs(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t))))
        return tuple(torch.zeros_like(x) if (d:=torch.autograd.forward_ad.unpack_dual(x).tangent) is None else d for x in y)


@pytest.mark.parametrize('owner',(*OWNERS,*LEGACY))
def test_unwrapped_bounds_have_no_reverse_dependency(owner):
    v,run,bounds,positions=fixture(owner)
    for backend in ('native','warp'):
        y=outputs(run(v,backend=backend))
        g=bars(y,v,tuple(torch.full_like(x,float('nan')) if x.is_floating_point() else torch.zeros_like(x) for x in y))
        for k in bounds:assert torch.equal(g[k],torch.zeros_like(g[k])),(backend,owner,k,g[k])


@pytest.mark.parametrize('owner',(*OWNERS,*LEGACY))
def test_unwrapped_nan_bound_directions_leave_jvp_unchanged(owner):
    v,run,bounds,_=fixture(owner)
    t=tuple(torch.zeros_like(x) for x in v)
    ordinary=jvp(v,run,t)
    poisoned=tuple(torch.full_like(x,float('nan')) if k in bounds else d for k,(x,d) in enumerate(zip(v,t)))
    actual=jvp(v,run,poisoned)
    for a,b in zip(actual,ordinary):
        assert torch.isfinite(b).all(),owner
        close(a,b)


@pytest.mark.parametrize('owner',(*OWNERS,*LEGACY))
def test_wrapped_primal_reverse_and_forward_bounds_products(owner):
    v,run,bounds,_=fixture(owner,wrapped=True)
    a,b=outputs(run(v)),outputs(run(v,backend='warp'))
    for x,y in zip(a,b):close(x,y)
    seed=tuple(torch.linspace(.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if x.is_floating_point() else torch.zeros_like(x) for x in a)
    ga,gb=bars(a,v,seed),bars(b,v,seed)
    for k in bounds:close(ga[k],gb[k])
    t=tuple(torch.full_like(x,.003*(k+1)) if k in bounds else torch.zeros_like(x) for k,x in enumerate(v))
    actual=jvp(v,run,t)
    assert all(torch.isfinite(x).all() for x in actual),owner
    close(sum((x*b).sum() for x,b in zip(actual,seed)),sum((ga[k]*t[k]).sum() for k in bounds))


def test_unwrapped_singular_zero_seed_preserves_unused_bounds():
    v,run,bounds,_=fixture('barecasco')
    with torch.no_grad():v[0].zero_();v[1].zero_()
    from test_nativeBarecascoNormalAD import case
    # Viscosity's coincident gradient pole is computed but unused in the primal.
    # The zero-adjoint replay poisons positions, while the unwrapped bounds stay0.
    ctx,_,_,_=case(2)
    props=replace(ctx.properties,kernel=sph.KernelFunctions.ViscosityKernel)
    for backend in ('native','warp'):
        y=outputs(run(v,backend=backend,properties=props))
        g=bars(y,v,tuple(torch.zeros_like(x) for x in y))
        assert g[0].isnan().any()
        for k in bounds:assert torch.equal(g[k],torch.zeros_like(g[k]))
