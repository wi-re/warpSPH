"""Two-pass Barecasco normal/count and inherited unused-gradient replay."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close
from warpSPH.modules.surfaceDetection.wp_barecasco import computeBarecascoSurfaceDetectionWarp as bare


def case(dim=2,alias=False,correction=True,renorm=True):
    ctx,v,states,_=cover_case(dim,alias)
    def run(v,backend='native',adjacency='fixture',properties=None,threshold=1.5):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return bare(q,ctx.properties if properties is None else properties,d,barecascoThreshold=threshold,referenceParticles=r,adjacency=a,crkState=sph.CRKState(*v[10:14]) if correction else None,renormalizationState=v[14] if renorm else None,gradHState=(v[15],v[16]),queryVolumes=v[17],referenceVolumes=v[18])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def compare(v,run,oracle=None,categories=False,duality=True,**kw):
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
        if duality and all(torch.isfinite(x).all() for x in ga):close(sum((x*s).sum() for x,s in zip(j,seed)),sum((x*d).sum() for x,d in zip(ga,t)))
        assert not j[1].count_nonzero()


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,states,run=case(dim,alias)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('dim',[1,2,3])
def test_support_wrapper_products(support,dim):
    ctx,v,states,run=case(dim);compare(v,run,properties=replace(ctx.properties,supportMode=support))


@pytest.mark.parametrize('correction',[False,True])
@pytest.mark.parametrize('renorm',[False,True])
@pytest.mark.parametrize('dim',[1,2,3])
def test_correction_and_renormalization_replay(correction,renorm,dim):
    ctx,v,states,run=case(dim,correction=correction,renorm=renorm);compare(v,run)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_gates_and_products(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_directionality_gates(direction):
    ctx,v,states,run=case();ctx.query.kinds.copy_(torch.arange(7,device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(11,device=v[0].device)%3);compare(v,run,properties=replace(ctx.properties,operationMode=direction))


@pytest.mark.parametrize('branch',['empty','zero_cover','coincident','near','zero_h','negative_h','nan_h','nan_x','nan_A','nan_B','nan_gradA','nan_gradB','nan_L','nan_volume','nan_density','zero_A','negative_A'])
@pytest.mark.parametrize('dim',[1,2,3])
def test_zero_cover_singular_and_unused_gradient_replay(branch,dim):
    ctx,v,states,run=case(dim)
    with torch.no_grad():
        if branch=='empty':ctx.adjacency.numNeighbors.zero_()
        if branch in ('zero_cover','coincident','near'):
            ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[2].fill_(1);v[3].fill_(1);ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=2;ctx.adjacency.paddedJ[:2]=ctx.adjacency.paddedJ.new_tensor([1,2])
            if branch=='zero_cover':v[1][1,0]=.25;v[1][2,0]=-.25
            if branch=='near':v[1][1,0]=1e-30;v[1][2,0]=-1e-30
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch])
        if branch.startswith('nan_'):
            slot={'nan_h':2,'nan_x':1,'nan_A':10,'nan_B':11,'nan_gradA':12,'nan_gradB':13,'nan_L':14,'nan_volume':18,'nan_density':7}[branch];v[slot].fill_(float('nan'))
        if branch in ('zero_A','negative_A'):v[10].fill_(0 if branch=='zero_A' else -1)
    compare(v,run,categories=True,duality=branch not in ('zero_cover','near','coincident'))
    for which in ('normal','count','zero'):
        a,b=run(v),run(v,backend='warp');seed=(torch.ones_like(a[0]) if which=='normal' else torch.zeros_like(a[0]),torch.ones_like(a[1]) if which=='count' else torch.zeros_like(a[1]))
        for x,y in zip(bars(a,v,seed),bars(b,v,seed)):close(x,y)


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
    v=tuple(strided(x) for x in v);compare(v,run);old=torch.are_deterministic_algorithms_enabled()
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
    with torch.no_grad():v[0].add_(.0001)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_efficient_zero_seed_and_first_order():
    ctx,v,states,run=case();a=run(v);seed=tuple(torch._efficientzerotensor(x.shape,device=x.device,dtype=x.dtype) for x in a);g=bars(a,v,seed);assert all(not x.count_nonzero() for x in g)
    a=run(v);g=torch.autograd.grad(a,v,tuple(torch.ones_like(x) for x in a),allow_unused=True,create_graph=True);assert all(x is None or not x.requires_grad for x in g)


def equation(v,ctx,alias=False):
    import math
    D=v[0].shape[-1];x,y,h,g=v[:4];y=x if alias else y;g=h if alias else g;length=v[9]-v[8];normals=[];counts=[]
    for i in range(len(x)):
        zero=x[i].reshape(-1)[:0].sum();c=torch.zeros_like(x[i])+zero;entries=[]
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            dx=x[i]-y[j];dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);radius=dx.norm();p=3 if D==1 else 4
            def raw(H):
                q=radius/H;return (1-q).clamp(0,1)**p*(1+p*q)/H**D if bool(q<=1) else zero
            mode=ctx.properties.supportMode;w=(raw(h[i])+raw(g[j]))*.5 if mode in (sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric) else raw(h[i] if mode==sph.SupportScheme.Gather else g[j] if mode==sph.SupportScheme.Scatter else (h[i]+g[j])*.5)
            w=v[10][i]*(1+(v[11][i]*dx).sum())*w
            # An identity self displacement is identically zero. Eliminate
            # its unobservable opposing 1e14 partials before accumulation.
            unit=dx*0 if alias and i==j else dx/(radius+1e-14*h[i])
            active=bool(w>0);entries.append((j,unit,active))
            if active:c=c+unit
        norm=c.norm();n=c/norm if bool(norm>0) else c*0;num=zero
        for j,unit,active in entries:
            if active and ((bool(torch.acos((-(unit*n).sum()).clamp(-1,1))<=.75) and i!=j) or bool(n.norm()<=.5)):num=num+1
        normals.append(n);counts.append(num)
    return torch.stack(normals),torch.stack(counts)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_independent_normal_and_count_equation(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,lambda v:equation(v,ctx,alias))


@pytest.mark.parametrize('dim',[2,3])
def test_repaired_warp_alias_reverse_gradcheck(dim):
    ctx,v,states,run=case(dim,True)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical reference alias regression')
    # Warp's CUDA adjoint uses atomics. Bound repeatability with the unchanged
    # FP64 parity budget; the finite-difference comparison itself is unchanged.
    if v[0].is_cuda:
        repeated=[]
        for _ in range(3):
            y=run(v,backend='warp')[0];repeated.append(bars((y,),v,(torch.ones_like(y),)))
        for candidate in repeated[1:]:
            for a,b in zip(repeated[0],candidate):close(a,b)
    assert torch.autograd.gradcheck(lambda *x:run(x,backend='warp')[0],v,fast_mode=True,nondet_tol=5e-10 if v[0].is_cuda else 0.)


def projected(v,run,**kw):
    n,count=run(v,**kw);update=v[0].cos()*.01
    return update-(update*n).sum(-1)[:,None]*n,count


@pytest.mark.parametrize('dim',[1,2,3])
def test_projected_normal_composition(dim):
    ctx,v,states,run=case(dim);compare(v,lambda v,**kw:projected(v,run,**kw),lambda v:projected(v,lambda v:equation(v,ctx)))


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_projected_normal_gradcheck(dim):
    ctx,v,states,run=case(dim)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical composition contract')
    assert torch.autograd.gradcheck(lambda *x:projected(x,run),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('row_start',[1,3])
def test_direct_owned_global_self_reverse_and_jvp(row_start):
    from warpSPH.modules.surfaceDetection.native.nt_surface import _bare_normal
    ctx,v,states,public=case(correction=False,renorm=False)
    def run(values,backend='native'):
        if backend=='warp':return tuple(y[row_start:] for y in public(values,backend='warp'))
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return _bare_normal(sph.SPHContext(q,ctx.properties,d,a,r,sph.Corrections()),dict(rowStart=row_start,barecascoThreshold=1.5,samePositions=False))
    compare(v,run)


def test_frozen_grid_candidate_omissions():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(2);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0].zero_();v[1][1,0]=.500001;v[1][1,1]=.1;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3)
        q,r,d=states(v);grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode);v[2].fill_(2.)
    compare(v,run,adjacency=grid);assert not torch.equal(run(v,backend='warp')[0],run(v,backend='warp',adjacency=grid)[0])


@pytest.mark.parametrize('kernel,separation',[(sph.KernelFunctions.QuarticSpline,0.),(sph.KernelFunctions.ViscosityKernel,0.),(sph.KernelFunctions.AdhesionKernel,1.)])
def test_shared_kernel_singular_gate_replay(kernel,separation):
    ctx,v,states,run=case(2);ctx.domain.periodic.zero_();ctx.properties=replace(ctx.properties,kernel=kernel)
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][1,0]=separation;v[2].fill_(1);v[3].fill_(1);ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run,categories=True,duality=False)


def test_actual_calibration_and_saved_geometry_guard():
    ctx,v,states,run=case();compare(v,run,properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))
    y=run(v)
    with torch.no_grad():v[0].add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y,v,tuple(torch.ones_like(x) for x in y),allow_unused=True)
    values=list(v);values[0]=values[0].to(torch.float16)
    with pytest.raises((ValueError,TypeError,RuntimeError),match='float32|float64|dtype'):run(tuple(values))


def test_partial_symmetric_maximum_support_gate():
    ctx,v,states,run=case(2);ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].zero_();v[1][1,0]=.8;v[2].fill_(.2);v[3].fill_(1);ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run,properties=replace(ctx.properties,supportMode=sph.SupportScheme.PartialSymmetric))
    n,count=run(v,properties=replace(ctx.properties,supportMode=sph.SupportScheme.PartialSymmetric));assert n[0].abs().max()==1
    m,_=run(v,properties=replace(ctx.properties,supportMode=sph.SupportScheme.MeanSymmetric));assert not m.count_nonzero()
