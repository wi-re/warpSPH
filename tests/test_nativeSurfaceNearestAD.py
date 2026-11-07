"""Selected nearest-surface distance and normal gather; frozen integer winner."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close
from warpSPH.modules.surfaceDetection.wp_nearestSurfaceNormal import computeNearestSurfaceNormalWarp as nearest


def case(dim=2,alias=False):
    ctx,base,states,_=cover_case(dim,alias);device=base[0].device;dtype=base[0].dtype
    qmask=(torch.arange(len(base[0]),device=device)%3==0).to(dtype);rmask=(torch.arange(len(base[1]),device=device)%3==1).to(dtype)
    v=(*base,*(x.detach().clone().requires_grad_() for x in (qmask,rmask,base[0].cos(),base[1].sin())))
    def run(values,backend='native',adjacency='fixture',properties=None):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return nearest(q,ctx.properties if properties is None else properties,d,freeSurfaceMask=values[19],normals=values[21],referenceFreeSurfaceMask=values[19] if alias else values[20],referenceNormals=values[21] if alias else values[22],referenceParticles=r,adjacency=a,crkState=sph.CRKState(*values[10:14]),queryVolumes=values[17],referenceVolumes=values[18],renormalizationState=values[14],gradHState=(values[15],values[16]))
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def equation(v,ctx,alias=False):
    x,y,h,g=v[:4];y=x if alias else y;g=h if alias else g;rmask=v[19] if alias else v[20];rn=v[21] if alias else v[22];length=v[9]-v[8];distance=[];normal=[]
    for i in range(len(x)):
        winner=-1;best=1e30;zero=x[i].reshape(-1)[:0].sum()
        if bool(v[19][i]>.5):distance.append(zero);normal.append(v[21][i]);continue
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            if bool(rmask[j]<=.5):continue
            dx=x[i]-y[j];dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);squared=torch.dot(dx,dx);r=squared.sqrt() if bool(squared>0) else zero
            mode=ctx.properties.supportMode;support=h[i] if mode==sph.SupportScheme.Gather else g[j] if mode==sph.SupportScheme.Scatter else (h[i]+g[j])*.5 if mode==sph.SupportScheme.MeanSymmetric else torch.maximum(h[i],g[j])
            if bool(r>=support) and i!=j:continue
            if bool(r.detach()<best):winner=j;best=float(r.detach());value=r
        distance.append(value if winner>=0 else zero+1e30);normal.append(rn[winner] if winner>=0 else v[21][i])
    return torch.stack(distance),torch.stack(normal)


def compare(v,run,oracle=None,categories=False,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw)
        for x,y in zip(a,b):close(x,y)
        seed=tuple(torch.linspace(.2,.9,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for x,y in zip(ga,gb):
            close(x,y)
            if categories:assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
        if oracle is not None:
            z=oracle(v)
            for x,y in zip(a,z):close(x,y)
            for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=tuple(torch.autograd.forward_ad.unpack_dual(y).tangent for y in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw))
        if all(torch.isfinite(x).all() for x in ga):close(sum((x*s).sum() for x,s in zip(j,seed)),sum((x*d).sum() for x,d in zip(ga,t)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,lambda v:equation(v,ctx,alias))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,states,run=case(dim,alias)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('dim',[1,2,3])
def test_support_modes_and_independent_equation(support,dim):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,lambda v:equation(v,ctx))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_directionality_and_surface_override(direction):
    ctx,v,states,run=case();ctx.query.kinds.copy_(torch.arange(7,device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(11,device=v[0].device)%3);ctx.properties=replace(ctx.properties,operationMode=direction);compare(v,run)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_kernel_law_is_ignored(kernel):
    ctx,v,states,run=case();compare(v,run,lambda v:equation(v,ctx),properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('branch',['tie','own','mask_tie','empty','no_surface','masked','self_outside','cutoff','inside','coincident','near','nan_loser','nan_first','inf_normal','sentinel'])
@pytest.mark.parametrize('dim',[1,2,3])
def test_first_winner_masks_sentinel_and_boundary_reverse(branch,dim):
    ctx,v,states,run=case(dim);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][1,0]=.25;v[1][2,0]=-.25;v[2].fill_(1);v[3].fill_(1);v[19].zero_();v[20].fill_(1);a=ctx.adjacency;a.numNeighbors.zero_();a.numNeighbors[0]=2;a.paddedJ[:2]=a.paddedJ.new_tensor([1,2])
        if branch=='own':v[19][0]=1
        if branch=='mask_tie':v[19][0]=.5;v[20][1]=.5
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='no_surface':v[20].zero_()
        if branch=='masked':ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid);ctx.query.kinds[0]=1
        if branch=='self_outside':a.numNeighbors[0]=1;a.paddedJ[0]=0;v[1][0,0]=2
        if branch in ('cutoff','inside','coincident','near','sentinel'):
            a.numNeighbors[0]=1;v[1][1,0]={'cutoff':1.,'inside':.999,'coincident':0.,'near':1e-30,'sentinel':1e30}[branch]
            if branch=='sentinel':v[2].fill_(float('inf'));v[3].fill_(float('inf'))
        if branch in ('nan_loser','nan_first'):v[1][2 if branch=='nan_loser' else 1,0]=float('nan')
        if branch=='inf_normal':v[22][1].fill_(float('inf'))
    compare(v,run,categories=True)
    y=run(v);z=run(v,backend='warp');zero=tuple(torch.zeros_like(x) for x in y)
    for x,y in zip(bars(y,v,zero),bars(z,v,zero)):close(x,y)
    if branch=='tie':
        y=run(v);g=bars(y,v,(torch.zeros_like(y[0]),torch.ones_like(y[1])));close(g[22][1],torch.ones_like(g[22][1]));assert not g[22][2].count_nonzero()


@pytest.mark.parametrize('dim',[1,2,3])
def test_supplied_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():g=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=g);compare(v,run,adjacency=None)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,lambda v:equation(v,ctx));old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,tuple(torch.ones_like(y) for y in run(v))) for _ in range(2)]
        for x,y in zip(*g):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y,v,tuple(torch.ones_like(x) for x in y),allow_unused=True)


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
    t=tuple(x.detach().cos()*.001 for x in v)
    def outputs():
        y=run(v);g=bars(y,v,tuple(torch.ones_like(x) for x in y))
        with torch.autograd.forward_ad.dual_level():j=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t))))
        return *y,*g,*j
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[0].add_(.0001);v[21].add_(.003)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_unused_metadata_and_efficient_zero_seed():
    ctx,v,states,run=case();expected=run(v)
    with torch.no_grad():
        for k in (4,5,6,7,*range(10,19)):v[k].fill_(float('nan'))
    for x,y in zip(run(v),expected):close(x,y)
    y=run(v);g=bars(y,v,tuple(torch._efficientzerotensor(x.shape,device=x.device,dtype=x.dtype) for x in y));assert all(not x.count_nonzero() for x in g)


def test_first_order_version_and_float_guards():
    ctx,v,states,run=case();y=run(v);g=torch.autograd.grad(y,v,tuple(torch.ones_like(x) for x in y),allow_unused=True,create_graph=True);assert all(x is None or not x.requires_grad for x in g)
    y=run(v)
    with torch.no_grad():v[19].add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y,v,tuple(torch.ones_like(x) for x in y),allow_unused=True)
    bad=list(v);bad[21]=bad[21].to(torch.float16)
    with pytest.raises((ValueError,TypeError,RuntimeError),match='float32|float64|dtype'):run(tuple(bad))


def composed_nearest(v,run,**kw):
    distance,normal=run(v,**kw);h=v[2];update=v[0].cos()*.01
    beta=1+((h/.2)**3-1)*(distance/h).clamp(0,1)
    sigma=((distance-h)/(.5*h-h)).clamp(0,1)
    projected=update-(sigma*(update*normal).sum(-1))[:,None]*normal
    return beta,projected


@pytest.mark.parametrize('dim',[1,2,3])
def test_michel_decay_projection_composition(dim):
    ctx,v,states,run=case(dim)
    compare(v,lambda v,**kw:composed_nearest(v,run,**kw),lambda v:composed_nearest(v,lambda v:equation(v,ctx)))


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_decay_projection_gradcheck(dim):
    ctx,v,states,run=case(dim)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:composed_nearest(x,run),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('row_start',[1,3])
def test_direct_owned_global_self_reverse_and_jvp(row_start):
    from warpSPH.modules.surfaceDetection.native.nt_surface import _inherit
    ctx,v,states,public=case()
    def run(values,backend='native'):
        if backend=='warp':return tuple(y[row_start:] for y in public(values,backend='warp'))
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return _inherit(sph.SPHContext(q,ctx.properties,d,a,r,sph.Corrections()),dict(rowStart=row_start,queryFreeSurfaceMask=values[19][row_start:],referenceFreeSurfaceMask=values[20],queryNormals=values[21][row_start:],referenceNormals=values[22]))
    compare(v,run)


def test_frozen_grid_candidate_omissions():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(2);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0].zero_();v[2].fill_(.5);v[3].fill_(.5);v[19].zero_();v[20].zero_();v[20][2]=1;v[9].fill_(3)
        q,r,d=states(v);grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode);v[2].fill_(2.)
    compare(v,run,adjacency=grid);fixed=run(v,backend='warp',adjacency=grid);fresh=run(v,backend='warp');assert fixed[0][0]==1e30 and fresh[0][0]<2


def test_default_reference_mask_and_normals():
    ctx,v,states,run=case(2,True);q,r,d=states(v);prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS')
    try:
        for backend in ('native','warp'):
            os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
            a=nearest(q,ctx.properties,d,freeSurfaceMask=v[19],normals=v[21],adjacency=ctx.adjacency);b=run(v,backend=backend)
            for x,y in zip(a,b):close(x,y)
            seed=tuple(torch.ones_like(x) for x in a)
            for x,y in zip(bars(a,v,seed),bars(b,v,seed)):close(x,y)
    finally:
        if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
        else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
