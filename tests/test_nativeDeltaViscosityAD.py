"""Delta velocity diffusion products, clamped approach and Morris replay."""
from dataclasses import replace
from types import SimpleNamespace
import os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.deltaSPH.wp_viscosityDelta import computeVelocityDiffusionDeltaSPH
from test_nativeDeltaDensityAD import case as density_case,bars,geometry
from _liu_contract import close


def case(dim=2,alias=False,correction='all',inviscid=True,approach=True,morris=False,kernel=None):
    ctx,v,states,_=density_case(dim,alias,correction,kernel=kernel)
    def run(values,backend='native',adjacency='fixture',properties=None,**parameters):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        qc=ctx.corrections.crk[0];c=replace(qc,A=values[18],B=values[19],gradA=values[20],gradB=values[21]) if correction in ('crk','all') else None
        volume=correction in ('volume','all');renorm=values[22] if correction in ('renorm','all') else None
        options=dict(inviscid=inviscid,approachOnly=approach,morris=morris,alpha=.09,c_s=2.2,nu=.013);options.update(parameters)
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeVelocityDiffusionDeltaSPH(q,ctx.properties if properties is None else properties,d,adjacency=a,referenceParticles=r,queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],
            queryVolumes=values[16] if volume else None,referenceVolumes=(values[16] if alias else values[17]) if volume else None,crkState=c,renormalizationState=renorm,**options)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    run.roundoff=(ctx,alias,correction,False,None);run.velocity=(inviscid,approach,morris,.09,2.2,.013)
    return ctx,v,states,run


def equation(v,ctx,alias=False,correction='all',inviscid=True,approach=True,morris=False,alpha=.09,c_s=2.2,nu=.013):
    dx,r,g,volume,rho,rrho=geometry(v,ctx,alias,correction);h=v[2][:,None];u=v[8];ru=v[8] if alias else v[9];dv=u[:,None]-ru[None]
    squared=(dx*dx).sum(-1);mu=(dv*dx).sum(-1)/(squared+1e-14*h*h)
    if approach:mu=torch.where(mu>0,torch.zeros_like(mu),mu)
    factor=alpha*c_s*h/float(sph.sphKernel_xi(ctx.properties.kernel.value,ctx.domain.dim)) if inviscid else 2*(ctx.domain.dim+2)*nu
    value=(volume*mu*factor/(.5*(rho[:,None]+rrho[None])))[...,None]*g
    if morris and not inviscid:value=(volume*nu*(rho[:,None]+rrho[None])/rho[:,None]*(dx*g).sum(-1)/(squared+.0025*h*h))[...,None]*dv
    topology=torch.zeros_like(squared,dtype=torch.bool)
    for i in range(len(v[0])):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);topology[i,ctx.adjacency.paddedJ[begin:begin+count].long()]=True
    return torch.where(topology[...,None],value,0).sum(1)


def compare(v,run,independent=None,**kwargs):
    config=getattr(run,'roundoff',None)
    bounded=(config is not None and v[0].dtype==torch.float32 and v[0].shape[1]==1 and config[0].properties.kernel.value in (0,20)
        and not config[0].properties.calibrateNormalization and not config[0].query.kinds.count_nonzero() and not config[0].reference.kinds.count_nonzero())
    geometry_roles=(0,1,12,13)
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b);seed=torch.linspace(-.2,.8,a.numel(),device=a.device,dtype=a.dtype).reshape(a.shape) if weighted else torch.ones_like(a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            if not (bounded and k in geometry_roles):close(x,y)
        assert all(torch.isfinite(x).all() for x in (*ga,*gb,a,b))
        oracle=()
        if independent is not None:
            oracle_inputs=tuple(x.detach().double().requires_grad_() for x in v) if v[0].dtype==torch.float32 else v
            z=independent(oracle_inputs);close(a,z.to(a.dtype));gz=bars(z,oracle_inputs,seed.to(z.dtype));oracle=(gz,)
            for k,(x,y) in enumerate(zip(ga,gz)):
                if not (bounded and k in geometry_roles):close(x,y.to(x.dtype))
        if bounded:
            from _delta_density_roundoff import assert_products
            assert_products(v,*config[:1],seed,*config[1:],ga,gb,*oracle,velocity=run.velocity)
        direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kwargs)).tangent
        close((tangent*seed).sum(),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,independent=lambda x:equation(x,ctx,alias))


@pytest.mark.parametrize('inviscid',[False,True])
@pytest.mark.parametrize('approach',[False,True])
@pytest.mark.parametrize('morris',[False,True])
@pytest.mark.parametrize('correction',['raw','volume','crk','renorm','all'])
def test_physical_branches_and_corrections(inviscid,approach,morris,correction):
    dim=1+(int(inviscid)+int(approach)+int(morris))%3;ctx,v,states,run=case(dim,correction=correction,inviscid=inviscid,approach=approach,morris=morris)
    compare(v,run,independent=lambda x:equation(x,ctx,correction=correction,inviscid=inviscid,approach=approach,morris=morris))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('morris',[False,True])
def test_actual_reverse_forward_gradcheck(dim,morris):
    ctx,v,states,run=case(dim,inviscid=False,morris=morris)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)
@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_metadata(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run);old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[8])) for _ in range(3)]
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_fixed_prebuilt_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim)
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        with torch.no_grad():fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
        original=run;run=lambda values:original(values,adjacency=fixed)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[8].mul_(1.02);v[10].add_(.03)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)






@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('morris',[False,True])
def test_all_kernel_products(kernel,morris):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3,inviscid=False,morris=morris,kernel=kernel);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_policies_independent_equation(dim,support):
    ctx,v,states,run=case(dim,inviscid=False);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx,inviscid=False))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_normalization(direction,calibration):
    ctx,v,states,run=case(2);ctx.query.kinds[::2]=1;ctx.reference.kinds[::3]=1
    props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3,positiveDivergence=True)
    compare(v,run,properties=props)


def branch_case(branch,morris=False,correction='raw'):
    ctx,v,states,run=case(2,correction=correction,inviscid=False,approach=True,morris=morris);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][:,0]=.25;v[2].fill_(1);v[3].fill_(1);v[6].fill_(1);v[7].fill_(2);v[8].zero_();v[9].zero_();v[8][:,0]=1
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        if branch=='self':a.paddedJ[0]=0
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='masked':ctx.query.kinds[0]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='reference_masked':ctx.reference.kinds[1]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='coincident':v[1][1].zero_()
        if branch=='cutoff':v[1][:,0]=1
        if branch=='outside':v[1][:,0]=1.2
        if branch=='receding':v[8][:,0]=-1
        if branch=='zero_mu':v[8].zero_();v[8][:,1]=1
        if branch=='zero_velocity':v[8].zero_()
        if branch=='zero_volume':v[17].zero_()
    return ctx,v,states,run


@pytest.mark.parametrize('branch',['self','empty','masked','reference_masked','coincident','cutoff','outside','receding','zero_mu','zero_velocity','zero_volume'])
@pytest.mark.parametrize('morris',[False,True])
def test_clamps_zero_factors_and_morris_override(branch,morris):
    ctx,v,states,run=branch_case(branch,morris,correction='volume' if branch=='zero_volume' else 'raw');compare(v,run)
    y=run(v);g=bars(y,v,torch.ones_like(y))
    if branch in ('empty','masked','reference_masked','coincident','cutoff','outside','zero_velocity','zero_volume') or (branch in ('receding','zero_mu') and not morris):assert not y.count_nonzero()
    if branch=='zero_volume':assert g[17].count_nonzero()
    if branch=='receding' and morris:assert y.count_nonzero()
    if branch=='zero_mu':assert g[0].count_nonzero() if not morris else y.count_nonzero()


def test_zero_seed_unused_roles_and_float_version_guard():
    ctx,v,states,run=case();y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    g=bars(run(v),v,torch.ones_like(y))
    for k in (4,5,10,11,14,15,16,23):assert not g[k].count_nonzero()
    y=run(v)
    with torch.no_grad():v[18].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y.sum(),v,allow_unused=True)


def test_overwritten_morris_reverse_and_selected_forward_map():
    ctx,v,states,run=branch_case('compressing',morris=True,correction='volume')
    with torch.no_grad():v[7].fill_(-1)
    a=run(v);b=run(v,backend='warp');close(a,b);assert not a.count_nonzero()
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v),v,seed);gb=bars(run(v,backend='warp'),v,seed)
        for x,y in zip(ga,gb):
            close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
    z=equation(v,ctx,correction='volume',inviscid=False,morris=True);gz=bars(z,v,torch.ones_like(z));assert all(x.isfinite().all() for x in gz)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[6]=torch.autograd.forward_ad.make_dual(v[6],torch.ones_like(v[6]));tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    assert tangent.isfinite().all() and tangent.count_nonzero();close(tangent.sum(),gz[6].sum())


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_inviscid_alias_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim,alias=True,correction='raw')
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


def reverse_categories(v,run,**kwargs):
    a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b)
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v,**kwargs),v,seed);gb=bars(run(v,backend='warp',**kwargs),v,seed)
        for x,y in zip(ga,gb):
            close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))


@pytest.mark.parametrize('scenario',[
    (sph.KernelFunctions.Wendland2,0.,False),(sph.KernelFunctions.Wendland2,0.,True),
    (sph.KernelFunctions.CubicSpline,1e-16,False),(sph.KernelFunctions.CubicSpline,1e-16,True),
    (sph.KernelFunctions.ViscosityKernel,0.,False),(sph.KernelFunctions.ViscosityKernel,0.,True),
    (sph.KernelFunctions.AdhesionKernel,1.,False),(sph.KernelFunctions.AdhesionKernel,1.,True),
    (sph.KernelFunctions.ViscosityKernel,1.2,False),(sph.KernelFunctions.ViscosityKernel,1.2,True)])
def test_kernel_boundary_reverse_categories(scenario):
    kernel,separation,morris=scenario;ctx,v,states,run=branch_case('compressing',morris=morris,correction='all');ctx.properties=replace(ctx.properties,kernel=kernel)
    with torch.no_grad():v[0].zero_();v[1].zero_();v[1][:,0]=separation
    reverse_categories(v,run)


@pytest.mark.parametrize('branch',['zero_query_density','zero_reference_density','zero_mean_density','outside_zero_mean'])
@pytest.mark.parametrize('morris',[False,True])
def test_singular_physical_reverse_categories(branch,morris):
    ctx,v,states,run=branch_case('outside' if branch=='outside_zero_mean' else 'compressing',morris=morris,correction='volume')
    with torch.no_grad():
        if branch=='zero_query_density':v[6].zero_()
        elif branch=='zero_reference_density':v[7].zero_()
        else:v[7].fill_(-1)
    reverse_categories(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('morris',[False,True])
def test_public_wrapper_and_velocity_feedback(dim,morris,monkeypatch):
    from warpSPH.modules.deltaSPH.velocityDissipation import computeVelocityDiffusion
    from warpSPH.enumTypes import ViscosityTerm
    ctx,v,states,run=case(dim,alias=True,correction='raw',inviscid=False,morris=morris)
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain,dim=dim)
    config=SimpleNamespace(diffusionParams=SimpleNamespace(inviscid=False,approachOnly=True,inviscidAlpha=.09,viscidNu=.013,viscousTerm=ViscosityTerm.morris1997 if morris else ViscosityTerm.monaghanGingold),fluid=SimpleNamespace(restDensity=1.3,fixedSoundSpeed=2.2))
    def evaluate(values,backend='native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);q,r,d=states(values);cfg.domain=d;q.velocities=values[8]
        rate=computeVelocityDiffusion(q,cfg,config,ctx.adjacency,wall=False)
        updated=q.velocities+.01*rate;q.velocities=updated
        feedback=computeVelocityDiffusion(q,cfg,config,ctx.adjacency,wall=False)
        return rate,updated,feedback
    a=evaluate(v);b=evaluate(v,'warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(x.detach().cos()*.1 for x in a);ga=bars(a,v,seed);gb=bars(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():
        tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in evaluate(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))))
    close(sum((s*t).sum() for s,t in zip(seed,tangent)),sum((g*t).sum() for g,t in zip(ga,direction)))


def test_empty_populations_have_zero_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeVelocityDiffusionDeltaSPH(q,ctx.properties,d,adjacency=adj,referenceParticles=r,queryVelocities=v[8][:0],referenceVelocities=v[9][:0])
    assert y.shape==(0,ctx.domain.dim);assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


def test_inviscid_ignores_morris_and_viscosity_scalar():
    ctx,v,states,run=case(2,inviscid=True,morris=False)
    compare(v,run,independent=lambda x:equation(x,ctx,inviscid=True,morris=True,nu=float('nan')),morris=True,nu=float('nan'))
