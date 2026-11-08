"""Linear mask dilation with frozen scalar-kernel admission and replay."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close
from _sum_contract import oracle as sum_equation
from warpSPH.modules.surfaceDetection.wp_dilate import dilateSurfaceMaskWarp as dilate


def case(dim=2,alias=False,correction=True,volume=True):
    ctx,v,states,_=cover_case(dim,alias)
    mask=(torch.arange(len(v[1]),device=v[0].device,dtype=v[0].dtype)*.71).cos()
    v=(*v,mask.detach().requires_grad_())
    def run(v,backend='native',adjacency='fixture',properties=None):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return dilate(q,ctx.properties if properties is None else properties,d,v[19],referenceParticles=r,adjacency=a,crkState=sph.CRKState(*v[10:14]) if correction else None,queryVolumes=v[17] if volume else None,referenceVolumes=v[18] if volume else None,renormalizationState=v[14],gradHState=(v[15],v[16]))
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def compare(v,run,equation=None,finite=True,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw);close(a,b)
        seed=torch.linspace(.2,.9,len(a),device=a.device,dtype=a.dtype) if weighted else torch.ones_like(a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'gradient role{k}: {e}') from e
        if finite:assert all(torch.isfinite(x).all() for x in (a,b,*ga,*gb))
        if equation is not None:
            z=equation(v);close(a,z)
            for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():
            j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw)).tangent
        if finite:close((j*seed).sum(),sum((x*d).sum() for x,d in zip(ga,t)))
        assert torch.isfinite(j).all()


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_and_jvp(dim,alias):
    ctx,v,states,run=case(dim,alias)
    def equation(values):
        q,r,d=states(values);packed=(*values[:14],values[17],values[18],values[19])
        return sum_equation(packed,d,ctx.properties,ctx.adjacency,q.kinds,r.kinds)
    compare(v,run,equation)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,states,run=case(dim,alias,volume=False)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_admission_and_products(kernel):
    ctx,v,states,run=case();compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_all_support_policies(support):
    ctx,v,states,run=case();compare(v,run,properties=replace(ctx.properties,supportMode=support))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_all_directionality_masks(direction):
    ctx,v,states,run=case()
    ctx.query.kinds.copy_(torch.arange(len(v[0]),device=v[0].device,dtype=torch.int32)%3)
    ctx.reference.kinds.copy_(torch.arange(len(v[1]),device=v[0].device,dtype=torch.int32)%3)
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


@pytest.mark.parametrize('branch',['zero_h','negative_h','nan_h','viscosity_origin','adhesion_cutoff','nan_A','nan_B','nan_gradA','nan_renorm','zero_rho','nan_mass'])
def test_singular_and_unused_reverse_replay(branch):
    ctx,v,states,run=case(volume=False)
    props=ctx.properties
    with torch.no_grad():
        ctx.domain.periodic.fill_(True);v[8].zero_();v[9].fill_(4.)
        v[0].fill_(.2);v[1].fill_(.1);v[2].fill_(.8);v[3].fill_(.9)
        ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
        if branch=='zero_h':v[2].zero_();v[3].zero_()
        elif branch=='negative_h':v[2].neg_();v[3].neg_()
        elif branch=='nan_h':v[2].fill_(float('nan'))
        elif branch=='viscosity_origin':
            v[0].zero_();v[1].zero_();props=replace(props,kernel=sph.KernelFunctions.ViscosityKernel)
        elif branch=='adhesion_cutoff':
            v[0].zero_();v[1].zero_();v[0][:,0]=1;v[2].fill_(1);v[3].fill_(1);props=replace(props,kernel=sph.KernelFunctions.AdhesionKernel)
        elif branch=='nan_A':v[10].fill_(float('nan'))
        elif branch=='nan_B':v[11].fill_(float('nan'))
        elif branch=='nan_gradA':v[12].fill_(float('nan'))
        elif branch=='nan_renorm':v[14].fill_(float('nan'))
        elif branch=='zero_rho':v[7].zero_()
        elif branch=='nan_mass':v[5].fill_(float('nan'))
    compare(v,run,finite=False,properties=props)
    y=run(v,properties=props);z=run(v,backend='warp',properties=props)
    ga,gb=bars(y,v,torch.zeros_like(y)),bars(z,v,torch.zeros_like(z))
    for a,b in zip(ga,gb):close(a,b)
    # With no wrap, even singular kernel replay has no box-bound dependency.
    for k in (8,9):assert not ga[k].count_nonzero()
    # Exercise the existing Sum consumer after extracting its shared kernel
    # replay. Both consumers must still match their own Warp entrypoints.
    from warpSPH.modules.util.wp_sum import warpSum
    def sum_run(values,backend='native'):
        q,r,d=states(values);old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return warpSum(q,props,d,values[19],adjacency=ctx.adjacency,referenceParticles=r,crkState=sph.CRKState(*values[10:14]),renormalizationState=values[14],gradHState=(values[15],values[16]))
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    compare(v,sum_run,finite=False)


@pytest.mark.parametrize('dim',[1,2,3])
def test_supplied_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=fixed);compare(v,run,adjacency=None)


def test_frozen_grid_candidate_omissions():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case();ctx.domain.periodic.zero_()
    with torch.no_grad():
        v[0].zero_();v[1].fill_(1.2);v[1][0].zero_();v[1][1,0]=.500001;v[1][1,1]=.1;v[2].fill_(.5);v[3].fill_(.5);v[9].fill_(3);v[10].fill_(1);v[11].zero_();v[19].fill_(1)
        q,r,d=states(v);fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode);v[2].fill_(2.)
    compare(v,run,adjacency=fixed)
    y=run(v,backend='warp',adjacency=fixed);seed=torch.zeros_like(y);seed[0]=1;g=bars(y,v,seed)[19]
    assert g[1]>0 and g[2]==0
    assert not torch.equal(y[0],run(v,backend='warp')[0])


@pytest.mark.parametrize('widths',[(torch.int32,torch.int32),(torch.int32,torch.int64),(torch.int64,torch.int32),(torch.int64,torch.int64)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency
    a.paddedJ=torch.cat((a.paddedJ.new_full((2,),-1),a.paddedJ,a.paddedJ.new_full((3,),-1))).to(widths[0]);a.edgeOffsets=(a.edgeOffsets+2).to(widths[1]);a.numNeighbors[1]=0;a.paddedJ[3]=a.paddedJ[2]
    def strided(x):
        store=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);store[...,0]=x.detach();return store[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run)
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);all_g=[bars(run(v),v,torch.ones_like(v[2])) for _ in range(3)]
        for g in all_g[1:]:
            for x,y in zip(g,all_g[0]):torch.testing.assert_close(x,y,rtol=0,atol=0,equal_nan=True)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.numNeighbors[0]-=1
    with pytest.raises(RuntimeError,match='topology changed|modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('row_start',[1,3,6])
def test_direct_owned_rows_reverse_and_jvp(row_start):
    from warpSPH.modules.surfaceDetection.native.nt_surface import _dilate_mask
    ctx,v,states,public=case()
    def run(values,backend='native'):
        if backend=='warp':return public(values,backend='warp')[row_start:]
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=replace(ctx.adjacency,edgeOffsets=ctx.adjacency.edgeOffsets[row_start:],numNeighbors=ctx.adjacency.numNeighbors[row_start:],numRows=len(q.supports))
        c=sph.Corrections(crk=sph.CRKState(*(values[k][row_start:] for k in range(10,14))),volumes=(values[17][row_start:],values[18]))
        return _dilate_mask(sph.SPHContext(q,ctx.properties,d,a,r,c),dict(rowStart=row_start,freeSurfaceMask=values[19]))
    compare(v,run)


def public_case(dim=2,iterations=2):
    from types import SimpleNamespace
    from warpSPH.modules.surfaceDetection.dilation import dilateSurface
    ctx,v,states,_=case(dim,alias=True,correction=False,volume=False)
    def run(values,backend='native'):
        q,r,d=states(values);old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return dilateSurface(q,values[19],SimpleNamespace(domain=d,kernel=ctx.properties.kernel),None,SimpleNamespace(expansionIterations=iterations),ctx.adjacency)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return ctx,v,run


@pytest.mark.parametrize('iterations',[0,1,3])
def test_public_repeated_sum_is_linear(iterations):
    ctx,v,run=public_case(iterations=iterations);compare(v,run)
    left=run((*v[:19],v[19]*2+.3));right=2*run(v)+.3*run((*v[:19],torch.ones_like(v[19])));close(left,right)


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_repeated_public_gradcheck(dim):
    ctx,v,run=public_case(dim)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,base=case(dim,volume=False);fixed='fixture'
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        with torch.no_grad():fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    run=lambda values:base(values,adjacency=fixed)
    t=tuple(x.detach().cos()*.001 for x in v)
    def evaluate():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)))).tangent
        return y,*g,j
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):evaluate()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=evaluate()
    with torch.no_grad():v[19].add_(.01)
    graph.replay();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):expected=evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    for x,y in zip(captured,expected):close(x,y)


def test_efficient_zero_first_order_and_saved_float_guards():
    ctx,v,states,run=case(volume=False)
    y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    g=torch.autograd.grad(run(v).sum(),v,create_graph=True,allow_unused=True);assert all(x is None or not x.requires_grad for x in g)
    y=run(v)
    with torch.no_grad():v[19].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    with torch.autograd.forward_ad.dual_level():
        dual=list(v);dual[0]=torch.autograd.forward_ad.make_dual(v[0],torch.ones_like(v[0])*.001);y=run(tuple(dual))
        with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(y.sum(),v,allow_unused=True)


def test_actual_calibration_and_unread_nan_metadata():
    ctx,v,states,run=case()
    compare(v,run,properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))
    with torch.no_grad():
        for k in (4,5,6,7,12,13,14,15,16,17,18):v[k].fill_(float('nan'))
    compare(v,run)


def test_paired_crk_ignores_reference_coefficients():
    from warpSPH.modules.surfaceDetection.wp_dilate import dilateSurfaceMaskWarp
    ctx,v,states,_=case();right=ctx.corrections.crk[1]
    extra=tuple(torch.full_like(getattr(right,k),float('nan')).requires_grad_() for k in ('A','B','gradA','gradB'))
    values=(*v,*extra)
    def run(values,backend='native'):
        q,r,d=states(values);old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return dilateSurfaceMaskWarp(q,ctx.properties,d,values[19],adjacency=ctx.adjacency,referenceParticles=r,crkState=(sph.CRKState(*values[10:14]),sph.CRKState(*values[20:24])),queryVolumes=values[17],referenceVolumes=values[18])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    compare(values,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('branch',['right_nan','left_nan','both_nan','zero_tie','positive_negative_zero','negative_positive_zero','negative_zero_tie'])
def test_maximum_support_nan_and_signed_zero_directions(dim,branch):
    ctx,v,states,base=case(dim)
    left,right={'right_nan':(.8,float('nan')),'left_nan':(float('nan'),.8),'both_nan':(float('nan'),float('nan')),'zero_tie':(0.,0.),'positive_negative_zero':(0.,-0.),'negative_positive_zero':(-0.,0.),'negative_zero_tie':(-0.,-0.)}[branch]
    with torch.no_grad():
        ctx.domain.periodic.zero_();v[0].fill_(.2);v[1].fill_(.1);v[2].fill_(left);v[3].fill_(right);ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=1;ctx.adjacency.paddedJ[0]=1
    props=replace(ctx.properties,supportMode=sph.SupportScheme.PartialSymmetric)
    compare(v,base,finite=False,properties=props)
    from warpSPH.modules.util.wp_sum import warpSum
    def sum_run(values,backend='native'):
        q,r,d=states(values);old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return warpSum(q,props,d,values[19],adjacency=ctx.adjacency,referenceParticles=r,crkState=sph.CRKState(*values[10:14]),queryVolumes=values[17],referenceVolumes=values[18])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    compare(v,sum_run,finite=False)
