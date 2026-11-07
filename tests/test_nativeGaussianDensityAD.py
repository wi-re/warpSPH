"""Inutsuka's truncated Gaussian density and gradient products."""
from dataclasses import replace
import math,os
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.godunov.wp_inutsuka import _GAUSS_DENSITY,computeGaussianDensityWarp
from warpSPH.modules.godunov.native.nt_godunov import native_spec
from warpSPHCore.autograd.operator_spec import launchOperator
from test_nativeCRKOperators import fixture
from test_nativeDeltaDensityAD import bars
from _liu_contract import close


def case(dim=2,alias=False,provided=True):
    ctx,e=fixture(dim,sph.get_torch_precision(),equal=alias);q,r=ctx.query,ctx.reference;qc,rc=ctx.corrections.crk
    L=(torch.eye(dim,device=q.positions.device,dtype=q.positions.dtype)+.03).expand(len(q.positions),-1,-1).clone()
    data=(q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,ctx.domain.min,ctx.domain.max,q.supports*.29,r.supports*.31,*ctx.corrections.volumes,qc.A,qc.B,qc.gradA,qc.gradB,L,q.supports*.7,r.supports*.8,rc.A,rc.B,rc.gradA,rc.gradB)
    v=tuple(x.detach().clone().requires_grad_() for x in data)
    def states(values):
        q=replace(ctx.query,positions=values[0],supports=values[2],masses=values[4],densities=values[6]);r=q if alias else replace(ctx.reference,positions=values[1],supports=values[3],masses=values[5],densities=values[7]);return q,r,replace(ctx.domain,min=values[8],max=values[9])
    def run(values,backend='native',adjacency='fixture',properties=None,width=math.sqrt(2),corrections=False,public=False):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        props=ctx.properties if properties is None else properties
        if public:
            assert alias
            old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
            try:return computeGaussianDensityWarp(q,props,d,adjacency=a,widthFactor=width,gaussianH=values[10] if provided else None)
            finally:
                if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
                else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
        c=sph.Corrections()
        if corrections:
            left=replace(qc,A=values[14],B=values[15],gradA=values[16],gradB=values[17]);right=replace(rc,A=values[21],B=values[22],gradA=values[23],gradB=values[24]);c=sph.Corrections(volumes=(values[12],values[13]),crk=(left,right),renorm=values[18],gradH=(values[19],values[20]))
        context=replace(ctx,query=q,reference=r,domain=d,properties=props,adjacency=a,corrections=c)
        h=values[10] if provided else values[2]/3;rh=(values[10] if alias else values[11]) if provided else (values[2] if alias else values[3])/3
        return launchOperator(native_spec(_GAUSS_DENSITY,0) if backend=='native' else _GAUSS_DENSITY,context,widthFactor=sph.scalar_t(width),queryH=h,referenceH=rh)
    run.provided=provided;run.states=states
    return ctx,v,states,run


def equation(v,ctx,alias=False,provided=True,width=math.sqrt(2)):
    qx,rx,qh,rh,qm,rm,qrho,rrho,lo,hi,gh,rgh,*_=v
    if alias:rx=qx;rh=qh;rm=qm;rgh=gh
    dx=qx[:,None]-rx[None];length=hi-lo;dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);r2=dx.square().sum(-1)
    H=width*(gh if provided else qh/3)[:,None];J=width*(rgh if provided else rh/3)[None]
    def gaussian(h):return torch.where(r2<9*h*h,(math.pi*h*h)**(-ctx.domain.dim/2)*torch.exp(-r2/(h*h)),0)
    wi,wj=gaussian(H),gaussian(J);rho=.5*rm[None]*(wi+wj);gradient=(-.5*rm[None]*(2*wi/(H*H)+2*wj/(J*J)))[...,None]*dx
    rows=[];cols=[]
    for i in range(len(qx)):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);rows.extend([i]*count);cols.extend(ctx.adjacency.paddedJ[begin:begin+count].tolist())
    I=torch.tensor(rows,device=qx.device,dtype=torch.long);J=torch.tensor(cols,device=qx.device,dtype=torch.long)
    return torch.zeros_like(qx).index_add(0,I,gradient[I,J]),torch.zeros_like(qh).index_add(0,I,rho[I,J])


def compare(v,run,independent=None,**kwargs):
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs)
        for x,y in zip(a,b):close(x,y)
        seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape(x.shape) if weighted else torch.ones_like(x) for x in a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as error:raise AssertionError(f'gradient role {k}: {error}') from error
        assert all(torch.isfinite(x).all() for x in (*a,*b,*ga,*gb))
        if independent is not None:
            iv=tuple(x.detach().double().requires_grad_() for x in v) if v[0].dtype==torch.float32 else v;z=independent(iv)
            for x,y in zip(a,z):close(x,y.to(x.dtype))
            gz=bars(z,iv,tuple(t.to(z[0].dtype) for t in seed))
            for x,y in zip(ga,gz):close(x,y.to(x.dtype))
        directions=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)),**kwargs))
        close(sum((t*s).sum() for t,s in zip(tangent,seed)),sum((g*t).sum() for g,t in zip(ga,directions)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
@pytest.mark.parametrize('provided',[False,True])
def test_scalar_weighted_reverse_jvp_and_independent_equation(dim,alias,provided):
    ctx,v,states,run=case(dim,alias,provided);compare(v,run,independent=lambda x:equation(x,ctx,alias,provided))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('provided',[False,True])
def test_actual_reverse_forward_gradcheck(dim,provided):
    ctx,v,states,run=case(dim,provided=provided)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_alias_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim,alias=True)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('provided',[False,True])
def test_public_default_or_supplied_gaussian_widths(dim,provided):
    ctx,v,states,run=case(dim,alias=True,provided=provided);compare(v,run,public=True,independent=lambda x:equation(x,ctx,True,provided))


@pytest.mark.parametrize('width',[-2.,.25,1.,math.sqrt(2),2.5])
@pytest.mark.parametrize('dim',[1,2,3])
def test_width_and_compact_support_policies(width,dim):
    ctx,v,states,run=case(dim);compare(v,run,width=width,independent=lambda x:equation(x,ctx,width=width))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_ignored_kernel_selection(kernel):
    ctx,v,states,run=case();props=replace(ctx.properties,kernel=kernel);compare(v,run,properties=props)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_compact_support_policy_is_unread_for_csr(support):
    ctx,v,states,run=case();compare(v,run,properties=replace(ctx.properties,supportMode=support),independent=lambda x:equation(x,ctx))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_ignored_calibration(direction,calibration):
    ctx,v,states,run=case();ctx.query.kinds[1]=1;ctx.reference.kinds[3]=1;props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3);compare(v,run,properties=props)


@pytest.mark.parametrize('implicit',[False,True])
@pytest.mark.parametrize('dim',[1,2,3])
def test_reference_grid_candidate_products(dim,implicit):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=None if implicit else grid)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim);a=ctx.adjacency
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        with torch.no_grad():a=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    directions=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v,adjacency=a);g=bars(y,v,tuple(torch.ones_like(t) for t in y))
        with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)),adjacency=a))
        return *y,*g,*tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[0].mul_(1.01);v[10].mul_(1.02)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_unused_fields_and_corrections_have_zero_products_even_when_nan():
    ctx,v,states,run=case();a=run(v,corrections=True);g=bars(a,v,tuple(torch.ones_like(t) for t in a));ignored=[2,3,4,6,7,*range(12,25)]
    for k in ignored:assert not g[k].count_nonzero()
    with torch.no_grad():
        for k in ignored:v[k].fill_(float('nan'))
    for backend in ('native','warp'):
        b=run(v,backend=backend,corrections=True)
        for x,y in zip(a,b):close(x,y)
        for k,g in enumerate(bars(b,v,tuple(torch.ones_like(t) for t in b))):
            if k in ignored:assert not g.count_nonzero()


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run);old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,(torch.ones_like(v[0]),torch.ones_like(v[2]))) for _ in range(3)]
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(sum(t.sum() for t in y),v,allow_unused=True)


def reverse_categories(v,run,**kwargs):
    a=run(v,**kwargs);b=run(v,backend='warp',**kwargs)
    for x,y in zip(a,b):close(x,y)
    seeds=[tuple(torch.full_like(t,constant) for t in a) for constant in (1.,0.)]
    seeds.extend(tuple(torch.ones_like(t) if k==selected else torch.zeros_like(t) for k,t in enumerate(a)) for selected in (0,1))
    for seed in seeds:
        ga=bars(run(v,**kwargs),v,seed);gb=bars(run(v,backend='warp',**kwargs),v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:
                close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
            except AssertionError as error:raise AssertionError(f'singular role {k}: {error}') from error


@pytest.mark.parametrize('branch',['coincident','query_zero','reference_zero','negative_width','infinite_width','outside','at_cutoff','zero_mass','empty','masked','zero_factor'])
def test_boundaries_zero_and_singular_arithmetic(branch):
    ctx,v,states,run=case(2);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][:,0]=.25;v[10].fill_(.5);v[11].fill_(.5);a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        if branch=='coincident':v[1][1].zero_()
        if branch=='query_zero':v[10].zero_()
        if branch=='reference_zero':v[11].zero_()
        if branch=='negative_width':v[10].neg_();v[11].neg_()
        if branch=='infinite_width':v[10].fill_(float('inf'))
        if branch=='outside':v[1][:,0]=2.
        if branch=='at_cutoff':v[1][:,0]=1.5
        if branch=='zero_mass':v[5].zero_()
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='masked':ctx.query.kinds[0]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
    reverse_categories(v,run,width=0. if branch=='zero_factor' else 1.)
    if branch in ('coincident','negative_width','outside','at_cutoff','zero_mass','empty','masked'):compare(v,run,width=1.)


def test_zero_factor_reverse_and_float_metadata_guards():
    ctx,v,states,run=case();y=run(v);g=bars(y,v,tuple(torch._efficientzerotensor(t.shape,device=t.device,dtype=t.dtype) for t in y));assert all(not x.count_nonzero() for x in g)
    y=run(v)
    with torch.no_grad():v[10].mul_(1.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(sum(t.sum() for t in y),v,allow_unused=True)
    for mass in (v[5][:-1],v[5].to(torch.int32)):
        values=list(v);values[5]=mass
        with pytest.raises(RuntimeError,match='reference masses'):run(tuple(values))


def test_grid_keeps_reference_candidates_and_its_tail_omission():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(1);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0]=0.;v[1][1]=.500001;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3);v[10].fill_(.8);v[11].fill_(.8);v[5].zero_();v[5][1]=1.;v[5][2]=1.
    q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid,width=1.)
    y=run(v,backend='warp',adjacency=grid,width=1.);g=bars(y[1],v,torch.ones_like(y[1]))[5]
    assert g[1]>0 and g[2]==0
    assert bool((y[1]<run(v,backend='warp',width=1.)[1]).all())


def test_public_density_width_feedback_composition():
    ctx,v,states,run=case(alias=True)
    def evaluate(values,backend='native'):
        grad,rho=run(values,backend=backend,public=True);updated=list(values);updated[10]=values[10]+.0001*rho
        g,r=run(tuple(updated),backend=backend,public=True);return grad+.1*g,rho+.1*r
    compare(v,evaluate)


@pytest.mark.parametrize('implicit',[False,True])
def test_empty_population_and_inference_primal(implicit):
    ctx,v,states,run=case(alias=True);a=run(v)
    with torch.inference_mode():
        b=run(v)
        for x,y in zip(a,b):close(x,y)
    ctx.query.kinds=ctx.query.kinds[:0];ctx.reference.kinds=ctx.reference.kinds[:0]
    v=tuple(x[:0] if k in (0,1,2,3,4,5,6,7,10,11) else x for k,x in enumerate(v));empty=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=run(v,adjacency=None if implicit else empty,public=True);assert [tuple(t.shape) for t in y]==[(0,ctx.domain.dim),(0,)]
    assert all(not g.count_nonzero() for g in bars(y,v,tuple(torch.ones_like(t) for t in y)))


def test_density_and_gradient_reverse_through_reference_inutsuka_consumer():
    from warpSPH.modules.godunov.wp_inutsuka import computeInutsukaWarp
    from warpSPH.configurations.moduleConfigurations.diffusionParameters import DiffusionParameters
    ctx,v,states,run=case(1,alias=True);_,e=fixture(1,sph.get_torch_precision(),equal=True)
    with torch.no_grad():v[0][:,0]=torch.linspace(.1,.9,len(v[0]),device=v[0].device,dtype=v[0].dtype)
    p=DiffusionParameters();p.riemannSolver=0;p.stateLimiter=1;p.cubicVolume=True;p.interfaceClamp=True
    def evaluate(backend):
        g,rho=run(v,backend=backend,public=True);q,_,d=states(v);q=replace(q,densities=rho)
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']='warp'
        try:return computeInutsukaWarp(q,ctx.properties,d,p,1.4,g,order=1,cubic=True,adjacency=ctx.adjacency,queryVelocities=e['queryVelocities'],queryPressures=e['queryPressures'],gaussianH=v[10])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    for weighted in (False,True):
        a,b=evaluate('native'),evaluate('warp')
        for x,y in zip(a,b):close(x,y)
        seed=tuple(torch.linspace(-.2,.8,x.numel(),device=x.device,dtype=x.dtype).reshape(x.shape) if weighted else torch.ones_like(x) for x in a)
        for x,y in zip(bars(a,v,seed),bars(b,v,seed)):close(x,y)
