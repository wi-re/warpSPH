"""Simplified Godunov: public force/work, shared reconstruction and star AD."""
from dataclasses import replace
import os,math
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.godunov import computeGodunovWarp
from warpSPH.configurations.moduleConfigurations.diffusionParameters import DiffusionParameters


def close(a,b):
    tol=7e-5 if a.dtype==torch.float32 else 8e-10
    torch.testing.assert_close(a,b,rtol=tol,atol=tol,equal_nan=True)


def case(dim=2,solver=0,limiter=1,order=2,reconstruct=True,kernel=None,distinct=False):
    ctx,e=fixture(dim,sph.get_torch_precision(),equal=True);q=ctx.query
    if kernel is not None:ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel))
    p=DiffusionParameters();p.riemannSolver=solver;p.stateLimiter=limiter;p.riemannReconstruction=reconstruct
    p.reconstructionEtaCrit=.3;p.reconstructionEtaFold=.16;p.shockSwitchC=.5;p.timeCentredEnergy=True
    v=tuple(x.detach().requires_grad_() for x in (q.positions,q.supports,q.masses,q.densities,e['queryVelocities'],e['queryPressures'],e['queryVelocityTensor']*.1,torch.stack((q.positions*.07,q.positions*.13),1),e['queryVelocities']*.2,ctx.domain.min,ctx.domain.max))
    if distinct:v=(*v,*(x.detach().requires_grad_() for x in (q.positions+.017,q.supports*.93,q.masses*1.1,q.densities*.9)))
    def run(values,backend='native',adjacency='fixture',properties=None):
        x,h,m,rho,vel,P,J,G,A,lo,hi=values[:11]
        state=replace(q,positions=x,supports=h,masses=m,densities=rho)
        reference=replace(q,positions=values[11],supports=values[12],masses=values[13],densities=values[14]) if distinct else None
        active=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(active,sph.AdjacencyList):
            # Warp's compiled struct has one configured index ABI. Native
            # mixed-width CSR is an extension; preserve pairs in the control.
            active=replace(active,paddedJ=active.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=active.edgeOffsets.to(sph.get_torch_offset_dtype()))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeGodunovWarp(state,ctx.properties if properties is None else properties,replace(ctx.domain,min=lo,max=hi),p,1.4,order=order,adjacency=active,queryVelocities=vel,queryPressures=P,queryVelocityTensor=J,queryStateGradients=G,queryAccelerations=A,halfDt=.01,referenceParticles=reference)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx,p,v,run


def gradients(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def compare(v,run,finite=True,**kw):
    for weighted in (False,True):
        a=run(v,**kw);b=run(v,backend='warp',**kw)
        for x,y in zip(a,b):close(x,y)
        seed=tuple(x.detach().sin()*.1+.2 if weighted else torch.ones_like(x) for x in a)
        ga=gradients(a,v,seed);gb=gradients(b,v,seed)
        for x,y in zip(ga,gb):close(x,y)
        if finite:assert all(torch.isfinite(x).all() for x in (*a,*ga,*gb))
        else:
            # Singular kernel controls retain the reference's exact categories.
            for x,y in zip((*a,*ga),(*b,*gb)):
                assert torch.equal(torch.isnan(x),torch.isnan(y))
                assert torch.equal(torch.isposinf(x),torch.isposinf(y))
                assert torch.equal(torch.isneginf(x),torch.isneginf(y))
        direction=tuple(x.detach().cos()*.007 for x in v)
        # Pair forces are invariant under a uniform translation. Removing that
        # null direction avoids subtracting huge rounded position contributions
        # when a singular radial kernel is sampled by close neighbors.
        direction=(direction[0]-direction[0].mean(0,keepdim=True),*direction[1:])
        with torch.autograd.forward_ad.dual_level():
            tangents=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kw))
        close(sum((t.double()*s.double()).sum() for t,s in zip(tangents,seed)).to(v[0]),
              sum((g.double()*t.double()).sum() for g,t in zip(ga,direction)).to(v[0]))


@pytest.mark.parametrize('solver',range(6))
@pytest.mark.parametrize('limiter',range(4))
@pytest.mark.parametrize('reconstruct',[False,True])
@pytest.mark.parametrize('order',[1,2])
def test_shared_state_limiter_and_star_solver_products(solver,limiter,reconstruct,order):
    ctx,p,v,run=case(1+solver%3,solver,limiter,order,reconstruct);p.limiterType=solver%7;compare(v,run)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_geometry_reverse_and_jvp(kernel):
    k=list(sph.KernelFunctions).index(kernel);ctx,p,v,run=case(1+k%3,k%6,k%4,kernel=kernel)
    compare(v,run,properties=replace(ctx.properties,calibrateNormalization=False,n_h=1.6,supportMode=list(sph.SupportScheme)[k%len(sph.SupportScheme)]))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('limiter',[0,1])
def test_actual_reverse_forward_gradcheck(dim,limiter):
    ctx,p,v,run=case(dim,dim-1,limiter)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    p.shockSwitchC=0
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=4e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
def test_independent_first_order_acoustic_pair_equation(dim):
    ctx,p,v,run=case(dim,order=1);x,h,m,rho,vel,P,J,G,A,lo,hi=v
    # Pair 0 <- 1 only. Wendland C2 equation expanded independently.
    adj=ctx.adjacency;adj.numNeighbors.zero_();adj.numNeighbors[0]=1;adj.paddedJ[0]=1
    dx=x[0]-x[1];length=hi-lo;dx=dx-torch.floor(dx/length+.5).detach()*length;r=dx.norm();normal=dx/(r+1e-14*h[0]);u=((vel[1]-vel[0])*normal).sum()
    z0=(1.4*P[0]*rho[0]).sqrt();z1=(1.4*P[1]*rho[1]).sqrt();ps=(z0*P[1]+z1*P[0]+z1*z0*u)/(z0+z1);us=(z1*u+P[1]-P[0])/(z0+z1);ps=ps.clamp_min(0)
    C=(1.25,7/math.pi,21/(2*math.pi))[dim-1];power=3 if dim==1 else 4
    def gradient(H):
        z=r/H;rad=-C*power*(power+1)*(1-z).clamp_min(0)**(power-1)/H**(dim+2)
        return torch.where(z<=1,rad,0)*dx
    F=gradient(h[0])/rho[0]**2+gradient(h[1])/rho[1]**2
    acceleration=-m[1]*ps*F;energy=-m[1]*ps*(us-.01*(A[0]*normal).sum())*(normal*F).sum()
    a=run(v);expected=(torch.cat((acceleration[None],torch.zeros_like(a[0][1:]))),torch.cat((energy[None],torch.zeros_like(a[1][1:]))))
    for y,z in zip(a,expected):close(y,z)
    seed=tuple(torch.ones_like(x) for x in a)
    for y,z in zip(gradients(a,v,seed),gradients(expected,v,seed)):close(y,z)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_determinism_zero_seeds_and_mutation(widths):
    ctx,p,v,run=case();adj=ctx.adjacency;adj.paddedJ=adj.paddedJ.to(widths[0]);adj.edgeOffsets=adj.edgeOffsets.to(widths[1]);adj.numNeighbors[2]=0;adj.paddedJ[1]=adj.paddedJ[2]
    def strided(x):
        s=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);s[...,0]=x.detach();return s[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run)
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);out=[]
        for _ in range(3):
            y=run(v);out.append(gradients(y,v,tuple(torch.ones_like(x) for x in y)))
        for x,y in zip(out[0],out[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);seed=tuple(torch._efficientzerotensor(x.shape,device=x.device,dtype=x.dtype) for x in y)
    assert all(not x.count_nonzero() for x in gradients(y,v,seed))
    y=run(v);adj.paddedJ=adj.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_borrowed_grid_and_implicit_grid_reverse(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,p,v,run=case(dim);grid=buildCompactHashMap(v[0].detach(),v[0].detach(),v[1].detach(),v[1].detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_force_work_reverse_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,p,v,run=case(dim)
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():fixed_grid=buildCompactHashMap(v[0].detach(),v[0].detach(),v[1].detach(),v[1].detach(),ctx.domain.periodic,replace(ctx.domain,min=v[9],max=v[10]),mode=ctx.properties.supportMode)
        original=run
        run=lambda values:original(values,adjacency=fixed_grid)
    direction=tuple(x.detach().cos()*.01 for x in v)
    def outputs():
        y=run(v);g=gradients(y,v,tuple(torch.ones_like(x) for x in y))
        with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))))
        return *y,*g,*tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[5].mul_(1.03);v[6].add_(.01)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


@pytest.mark.parametrize('branch',['zero','equal','opposed','negative','rarefaction','compression','empty','coincident'])
@pytest.mark.parametrize('solver',range(6))
def test_state_guards_floors_and_wave_branches(branch,solver):
    ctx,p,v,run=case(1,solver,solver%4)
    with torch.no_grad():
        if branch=='zero':v[6].zero_();v[7].zero_()
        if branch=='equal':v[3].fill_(1);v[5].fill_(1);v[4].zero_();v[6].zero_();v[7].zero_()
        if branch=='opposed':v[6][::2].neg_();v[7][::2].neg_()
        if branch=='negative':v[5][1:3].fill_(-.01);p.shockSwitchC=0;p.riemannReconstruction=False
        if branch=='rarefaction':v[4].copy_(v[0]*20);p.shockSwitchC=0
        if branch=='compression':v[4].copy_(-v[0]*20)
        if branch=='empty':ctx.adjacency.numNeighbors.zero_()
        if branch=='coincident':v[0].fill_(.2)
    compare(v,run)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,1.])
def test_kernel_contact_boundary_reverse(kernel,separation):
    ctx,p,v,run=case(1,0,0,order=1,kernel=kernel);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[0][1]=separation;v[1].fill_(1)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run,finite=not (kernel==sph.KernelFunctions.ViscosityKernel or (kernel==sph.KernelFunctions.AdhesionKernel and separation==1.)))


@pytest.mark.parametrize('direction',[sph.OperationDirection.FluidToFluid,sph.OperationDirection.BoundaryToFluid,sph.OperationDirection.TrueAllToToAll])
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_ignored_fields(direction,calibration):
    ctx,p,v,run=case();ctx.query.kinds[3:]=1
    compare(v,run,properties=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.6))


def test_first_pass_acceleration_feeds_time_centred_work():
    ctx,p,v,run=case();p.timeCentredEnergy=False;a,_=run(v);p.timeCentredEnergy=True
    composed=(*v[:8],a,*v[9:]);y=run(composed)
    p.timeCentredEnergy=False;b,_=run(v,backend='warp');p.timeCentredEnergy=True;z=run((*v[:8],b,*v[9:]),backend='warp')
    for x,w in zip(y,z):close(x,w)
    seed=tuple(torch.ones_like(x) for x in y)
    for x,w in zip(gradients(y,v,seed),gradients(z,v,seed)):close(x,w)


@pytest.mark.parametrize('distinct',[False,True])
def test_distinct_geometry_and_input_version_guard(distinct):
    ctx,p,v,run=case(distinct=distinct);compare(v,run)
    y=run(v)
    with torch.no_grad():v[6].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)



def test_reference_singular_kernel_categories():
    test_kernel_contact_boundary_reverse(sph.KernelFunctions.ViscosityKernel,0.)
    test_kernel_contact_boundary_reverse(sph.KernelFunctions.AdhesionKernel,1.)


def test_near_origin_spline_gradient_value_feeds_star_work():
    test_kernel_contact_boundary_reverse(sph.KernelFunctions.CubicSpline,1e-16)


@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.ViscosityKernel])
def test_force_derivative_outside_support_is_zero(kernel):
    ctx,p,v,run=case(1,order=1,kernel=kernel);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[0][1]=1.2;v[1].fill_(1)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run)
    y=run(v);assert all(not x.count_nonzero() for x in y)
    assert all(not x.count_nonzero() for x in gradients(y,v,tuple(torch.ones_like(x) for x in y)))



@pytest.mark.parametrize('ratio',range(7))
def test_all_pair_ratio_state_reconstruction_products(ratio):
    ctx,p,v,run=case(1+ratio%3,ratio%6,0);p.limiterType=ratio;compare(v,run)
