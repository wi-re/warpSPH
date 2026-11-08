"""Discrete cone/raw-Maronne counts and inherited unused arithmetic replay."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from warpSPHCore.autograd.operator_spec import launchOperator
from warpSPH.modules.surfaceDetection.wp_barecascoCone import computeBarecascoConeCountWarp as cone
from warpSPH.modules.surfaceDetection.wp_maronne import _MARONNE_SURFACE_DETECTION,computeMaronneSurfaceDetection as maronne
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close
MODES=('cone','maronne')


def case(mode,dim=2,alias=False,volume=False,correction=True):
    ctx,v,states,_=cover_case(dim,alias)
    axes=torch.zeros_like(v[0]);axes[:,0]=-1
    v=(*v,axes.requires_grad_())
    def run(v,backend='native',properties=None,adjacency='fixture',angle=1.,public=False,row_start=0):
        q,r,d=states(v);p=ctx.properties if properties is None else properties;a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        crk=sph.CRKState(*v[10:14]) if correction else None
        options=dict(referenceParticles=r,adjacency=a,queryVolumes=v[17] if volume else None,referenceVolumes=v[18] if volume else None,crkState=crk,renormalizationState=v[14],gradHState=(v[15],v[16]))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            if mode=='cone' and row_start==0:return cone(q,p,d,v[19],angle,**options)
            if mode=='maronne' and public:return maronne(q,p,d,v[19],**options)
            context=replace(ctx,query=q,reference=r,domain=d,properties=p,adjacency=a,corrections=sph.Corrections(volumes=(options['queryVolumes'],options['referenceVolumes']),crk=crk,gradH=(v[15],v[16]),renorm=v[14]))
            original=_MARONNE_SURFACE_DETECTION
            extras=dict(surfaceNormals=v[19])
            if mode=='cone':
                from warpSPH.modules.surfaceDetection.wp_barecascoCone import _COMPUTEBARECASCOCONECOUNT
                original=_COMPUTEBARECASCOCONECOUNT;extras=dict(coverAxes=v[19],halfAngle=sph.scalar_t(angle))
            if backend=='native':
                from warpSPH.modules.surfaceDetection.native.nt_surface import native_spec
                return launchOperator(native_spec(original,1 if mode=='cone' else 4),context,**extras,rowStart=row_start)
            return launchOperator(original,context,**extras)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def compare(v,run,finite=True,oracle=None,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw);close(a,b)
        if oracle is not None:close(a,oracle())
        seed=torch.linspace(.2,.9,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a) if weighted else torch.ones_like(a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as error:raise AssertionError(f'role {k}: {error}') from error
        if finite:assert all(not x.count_nonzero() for x in (*ga,*gb))
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():
            dual=tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t))
            j=torch.autograd.forward_ad.unpack_dual(run(dual,**kw)).tangent
        assert j is not None and not j.count_nonzero()


@torch.no_grad()
def equation(v,ctx,mode,alias=False,angle=1.):
    x=v[0];y=x if alias else v[1];h=v[2];hr=h if alias else v[3];normal=v[19];length=v[9]-v[8]
    def displacement(a,b):
        z=a-b;return torch.where(ctx.domain.periodic,z-length*torch.floor(z/length+.5),z)
    out=x.new_zeros(len(x));xi=float(sph.sphKernel_xi(ctx.properties.kernel.value,ctx.domain.dim))
    for i in range(len(x)):
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            dx=displacement(x[i],y[j]);r=dx.norm()
            if mode=='cone':
                support=h[i] if ctx.properties.supportMode==sph.SupportScheme.Gather else hr[j] if ctx.properties.supportMode==sph.SupportScheme.Scatter else (h[i]+hr[j])/2 if ctx.properties.supportMode==sph.SupportScheme.MeanSymmetric else torch.maximum(h[i],hr[j])
                if i==j or r>support:continue
                out[i]+=int(torch.acos((-torch.dot(dx/r.clamp_min(1e-30),normal[i])).clamp(-1,1))<=angle)
            else:
                if r>=hr[j]:continue
                target=x[i]+normal[i]*h[i]/xi;jt=displacement(y[j],target);tau=normal[i]*0
                if x.shape[1]==2:tau=torch.stack((-normal[i,1],normal[i,0]))
                if x.shape[1]==3:tau=torch.stack((normal[i,1]*normal[i,2],-normal[i,0]*normal[i,2],normal[i,0]*normal[i,1]))
                limit=2**.5*hr[j]/xi
                hit=(r>=limit and jt.norm()<=hr[j]/xi) or (r<limit and torch.dot(normal[i],jt).abs()+torch.dot(tau,jt).abs()<hr[j]/xi)
                out[i]+=int(hit and i!=j and normal[i].norm()>.5)
    return out


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_zero_jvp_and_equation(mode,dim,alias):
    ctx,v,states,run=case(mode,dim,alias);compare(v,run,oracle=lambda:equation(v,ctx,mode,alias))


@pytest.mark.parametrize('mode',MODES)
def test_actual_reverse_forward_gradcheck(mode):
    ctx,v,states,run=case(mode,2 if mode=='cone' else 3)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_metadata_and_unused_products(mode,kernel):
    ctx,v,states,run=case(mode,1+list(sph.KernelFunctions).index(kernel)%3)
    compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_all_support_policies(mode,support):
    ctx,v,states,run=case(mode);compare(v,run,properties=replace(ctx.properties,supportMode=support))


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_all_directionality_masks(mode,direction):
    ctx,v,states,run=case(mode)
    ctx.query.kinds.copy_(torch.arange(len(v[0]),device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(len(v[1]),device=v[0].device)%3)
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


BRANCHES=('nan_axis','inf_axis','nan_hi','nan_hj','both_nan_h','zero_h','negative_h','zero_rho','nan_mass','nan_A','nan_B','nan_gradA','nan_renorm','outside_nan_axis','outside_nan_A','outside_zero_rho','self_nan_axis','nan_x','nan_lo','origin','viscosity_origin')


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('branch',BRANCHES)
def test_discrete_count_singular_and_unused_replay(mode,branch):
    ctx,v,states,run=case(mode);p=ctx.properties
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].fill_(.2);v[1].fill_(.1);v[2].fill_(.8);v[3].fill_(.9)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
        if 'nan_axis' in branch:v[19].fill_(float('nan'))
        if branch=='inf_axis':v[19].fill_(float('inf'))
        if branch in ('nan_hi','both_nan_h'):v[2].fill_(float('nan'))
        if branch in ('nan_hj','both_nan_h'):v[3].fill_(float('nan'))
        if branch=='zero_h':v[2].zero_();v[3].zero_()
        if branch=='negative_h':v[2].neg_();v[3].neg_()
        if 'zero_rho' in branch:v[7].zero_()
        if branch=='nan_mass':v[5].fill_(float('nan'))
        if 'nan_A' in branch:v[10].fill_(float('nan'))
        if branch=='nan_B':v[11].fill_(float('nan'))
        if branch=='nan_gradA':v[12].fill_(float('nan'))
        if branch=='nan_renorm':v[14].fill_(float('nan'))
        if branch.startswith('outside'):v[0][0].fill_(2.)
        if branch=='self_nan_axis':ctx.adjacency.paddedJ[0]=0
        if branch=='nan_x':v[0][0].fill_(float('nan'))
        if branch=='nan_lo':ctx.domain.periodic.fill_(True);v[8].fill_(float('nan'))
        if branch in ('origin','viscosity_origin'):v[0].zero_();v[1].zero_()
        if branch=='viscosity_origin':p=replace(p,kernel=sph.KernelFunctions.ViscosityKernel)
    compare(v,run,finite=False,properties=p)
    for value in (0.,float('nan')):
        a,b=run(v,properties=p),run(v,backend='warp',properties=p)
        for x,y in zip(bars(a,v,torch.full_like(a,value)),bars(b,v,torch.full_like(b,value))):close(x,y)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('volume',[False,True])
def test_nonzero_counts_and_public_threshold(mode,volume):
    ctx,v,states,run=case(mode,volume=volume)
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[0][:,0]=.1;v[2].fill_(.8);v[3].fill_(.9)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
        if volume:v[7].zero_();v[5].fill_(float('nan'));v[17].fill_(float('nan'));v[18].fill_(float('nan'))
    compare(v,run);assert run(v)[0]==1
    if mode=='maronne':
        public=run(v,public=True);close(public,(run(v)<.5).to(v[0].dtype));assert not public.requires_grad


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('index,offset',[(torch.int32,torch.int32),(torch.int32,torch.int64),(torch.int64,torch.int32),(torch.int64,torch.int64)])
def test_sparse_strides_duplicate_edges_and_determinism(mode,index,offset):
    ctx,v,states,run=case(mode);values=[]
    for x in v:
        buffer=x.new_empty((*x.shape[:-1],x.shape[-1]*2));view=buffer[...,::2];view.copy_(x.detach());values.append(view.detach().requires_grad_())
    v=tuple(values);a=ctx.adjacency;ids=a.paddedJ.long();prefix=5
    padded=torch.cat((torch.full((prefix,),-1,device=ids.device),ids,ids[:1])).to(index)
    counts=a.numNeighbors.clone();counts[2]=0
    sparse=replace(a,paddedJ=padded,edgeOffsets=(a.edgeOffsets+prefix).to(offset),numNeighbors=counts)
    # Add an actual duplicate to the first live row without reading padding.
    padded[prefix+1]=padded[prefix]
    compare(v,run,adjacency=sparse)
    prior=torch.are_deterministic_algorithms_enabled();torch.use_deterministic_algorithms(True)
    try:
        a1=run(v,adjacency=sparse);g1=bars(a1,v,torch.ones_like(a1));a2=run(v,adjacency=sparse);g2=bars(a2,v,torch.ones_like(a2))
        assert torch.equal(a1,a2) and all(torch.equal(x,y) for x,y in zip(g1,g2))
    finally:torch.use_deterministic_algorithms(prior)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('implicit',[False,True])
def test_fixed_and_implicit_grid_products(mode,implicit):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(mode);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=None if implicit else grid)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('width',[1,3,6])
def test_direct_owned_rows_keep_global_self_identity(mode,width):
    from warpSPH.modules.surfaceDetection.native.nt_surface import native_spec
    from warpSPH.modules.surfaceDetection.wp_barecascoCone import _COMPUTEBARECASCOCONECOUNT
    from warpSPHCore.type_config import scalar_t
    ctx,v,states,run=case(mode)
    def owned(values,backend='native'):
        if backend=='warp':return run(values,backend=backend)
        q,r,d=states(values);result=[]
        for start in range(0,len(q.positions),width):
            stop=min(start+width,len(q.positions));sl=slice(start,stop)
            query=replace(q,**{k:getattr(q,k)[sl] for k in ('positions','supports','masses','kinds','densities')})
            a=replace(ctx.adjacency,edgeOffsets=ctx.adjacency.edgeOffsets[sl],numNeighbors=ctx.adjacency.numNeighbors[sl],numRows=stop-start)
            crk=sph.CRKState(*(x[sl] for x in values[10:14]))
            context=replace(ctx,query=query,reference=r,domain=d,adjacency=a,corrections=sph.Corrections(crk=crk,gradH=(values[15][sl],values[16]),renorm=values[14][sl]))
            original=_COMPUTEBARECASCOCONECOUNT if mode=='cone' else _MARONNE_SURFACE_DETECTION
            extras=dict(coverAxes=values[19][sl],halfAngle=scalar_t(1.)) if mode=='cone' else dict(surfaceNormals=values[19][sl])
            result.append(launchOperator(native_spec(original,1 if mode=='cone' else 4),context,**extras,rowStart=start))
        return torch.cat(result)
    compare(v,owned)


@pytest.mark.parametrize('mode',MODES)
def test_saved_metadata_efficient_zero_and_first_order_scope(mode):
    ctx,v,states,run=case(mode);y=run(v)
    zero=torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype)
    assert all(not x.count_nonzero() for x in bars(y,v,zero))
    y=run(v);g=torch.autograd.grad(y,v,torch.ones_like(y),allow_unused=True,create_graph=True)
    assert all(x is None or not x.requires_grad for x in g)
    with torch.autograd.forward_ad.dual_level():
        dual=tuple(torch.autograd.forward_ad.make_dual(x,torch.ones_like(x)) for x in v)
        j=torch.autograd.forward_ad.unpack_dual(run(dual)).tangent
        with pytest.raises(NotImplementedError,match='first.order'):torch.autograd.grad(j,v,torch.ones_like(j),allow_unused=True)
    y=run(v);ctx.adjacency.numNeighbors.add_(0)
    with pytest.raises(RuntimeError,match='(topology|modified by an inplace)'):torch.autograd.grad(y,v,torch.ones_like(y),allow_unused=True)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_zero_jvp(mode,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,base=case(mode);adjacency=ctx.adjacency
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[0][:,0]=.1;v[2].fill_(.8);v[3].fill_(.9)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    run=lambda values:base(values,adjacency=adjacency)
    def evaluate():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():
            dual=tuple(torch.autograd.forward_ad.make_dual(x,torch.ones_like(x)) for x in v);j=torch.autograd.forward_ad.unpack_dual(run(dual)).tangent
        return y,*g,j
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):evaluate()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=evaluate()
    graph.replay();torch.cuda.synchronize()
    before=captured[0].clone()
    with torch.no_grad():v[19].neg_()
    graph.replay();torch.cuda.synchronize();assert not torch.equal(before,captured[0])
    for x,y in zip(captured,evaluate()):close(x,y)
    close(captured[0],base(v,backend='warp',adjacency=adjacency))


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('side',[-1,0,1])
def test_support_cutoff_reverse_admission(mode,side):
    ctx,v,states,run=case(mode)
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[0][:,0]=1.+side*1e-5;v[2].fill_(1.);v[3].fill_(1.)
        v[10].fill_(float('nan'));ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run,finite=False)


def test_cone_nan_axis_clamp_can_count_at_wide_angle():
    ctx,v,states,run=case('cone')
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[0][:,0]=.1;v[2].fill_(1.);v[3].fill_(1.);v[19].fill_(float('nan'))
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run,finite=False,angle=3.2);assert run(v,angle=3.2)[0]==1


@pytest.mark.parametrize('magnitude',[0.,.5,.50001,2.])
def test_maronne_normal_threshold(magnitude):
    ctx,v,states,run=case('maronne')
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[0][:,0]=.1;v[2].fill_(.8);v[3].fill_(.9);v[19].zero_();v[19][:,0]=-magnitude
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run)
    if magnitude<=.5:assert not run(v).count_nonzero()


@pytest.mark.parametrize('mode',MODES)
def test_nonfinite_input_directions_have_zero_selected_jvp(mode):
    ctx,v,states,run=case(mode)
    with torch.autograd.forward_ad.dual_level():
        dual=tuple(torch.autograd.forward_ad.make_dual(x,torch.full_like(x,float('nan'))) for x in v)
        tangent=torch.autograd.forward_ad.unpack_dual(run(dual)).tangent
    assert not tangent.count_nonzero()


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('kernel,separation',[(sph.KernelFunctions.ViscosityKernel,1e-30),(sph.KernelFunctions.AdhesionKernel,.5)])
def test_unused_scalar_kernel_singular_boundary(mode,kernel,separation):
    ctx,v,states,run=case(mode)
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[0][:,0]=separation;v[2].fill_(1.);v[3].fill_(1.)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    compare(v,run,finite=False,properties=replace(ctx.properties,kernel=kernel))


def test_cone_normalized_cover_public_composition():
    from warpSPH.modules.surfaceDetection.wp_barecascoCover import computeBarecascoCoverWarp
    ctx,v,states,base=case('cone')
    def run(values,backend='native'):
        q,r,d=states(values);prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            cover=computeBarecascoCoverWarp(q,ctx.properties,d,adjacency=ctx.adjacency,referenceParticles=r)
            axes=torch.nn.functional.normalize(cover,dim=-1,eps=1e-12)
            return base((*values[:19],axes),backend=backend,angle=.7)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    compare(v,run)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('volume,poison',[(False,'support'),(True,'density')])
def test_optional_crk_and_volume_replay(mode,volume,poison):
    ctx,v,states,run=case(mode,volume=volume,correction=False)
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].fill_(.2);v[1].fill_(.1);v[2].fill_(.8);v[3].fill_(.9)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
        v[10].fill_(float('nan'));v[11].fill_(float('nan'))
        if poison=='support':v[2].fill_(float('nan'))
        else:v[7].zero_();v[5].fill_(float('nan'))
    compare(v,run,finite=False)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.ViscosityKernel])
def test_calibrated_normalization_unused_kernel_replay(mode,kernel,monkeypatch):
    ctx,v,states,run=case(mode)
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[1].zero_();v[2].fill_(.8);v[3].fill_(.9)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    properties=replace(ctx.properties,kernel=kernel,calibrateNormalization=True,n_h=1.31)
    if kernel==sph.KernelFunctions.ViscosityKernel:
        # The real lattice includes the singular self value and produces zero,
        # which both public hosts reject. Inject a valid constant separately to
        # exercise the unused normalized-kernel adjoint, as in cover contracts.
        for backend in ('native','warp'):
            with pytest.raises(ValueError,match='finite and positive'):run(v,backend=backend,properties=properties)
        from importlib import import_module
        for module in ('warpSPHCore.util.latticeDensity','warpSPHCore.autograd.arg_extract'):
            monkeypatch.setattr(import_module(module),'latticeDensityFactor',lambda *a,**k:1.37)
    compare(v,run,finite=False,properties=properties)


@pytest.mark.parametrize('mode',MODES)
def test_frozen_grid_retains_omitted_newly_close_reference(mode):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(mode)
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[8].fill_(-4);v[9].fill_(4);v[0].zero_();v[0][:,0]=.1;v[1].fill_(2.);v[2].fill_(.4);v[3].fill_(.4)
        q,r,d=states(v);fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
        v[1][1].zero_();v[7][1]=0.
    compare(v,run,adjacency=fixed);assert not run(v,adjacency=fixed).count_nonzero()
    assert run(v,adjacency=None)[0]>0


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('poison',['viscosity','density'])
def test_aliased_self_pair_singular_replay(mode,poison):
    ctx,v,states,run=case(mode,alias=True);p=ctx.properties
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].zero_();v[2].fill_(1.)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=0
        if poison=='density':v[6].zero_()
        else:p=replace(p,kernel=sph.KernelFunctions.ViscosityKernel)
    compare(v,run,finite=False,properties=p)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('wrapped',[False,True])
def test_periodic_zero_replay_bounds_follow_actual_winding(mode,wrapped):
    ctx,v,states,run=case(mode)
    with torch.no_grad():
        ctx.domain.periodic.fill_(True);v[8].zero_();v[9].fill_(1.);v[0].fill_(.2);v[1].fill_(.1);v[2].fill_(.8);v[3].fill_(.9)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
        if wrapped:v[0][0].add_(2.)
        if mode=='cone':v[19].fill_(float('nan'))
        else:v[10].fill_(float('nan'))
    compare(v,run,finite=False)
    y=run(v);g=bars(y,v,torch.ones_like(y))
    for k in (8,9):
        if wrapped:assert g[k].isnan().all()
        else:assert not g[k].count_nonzero()
