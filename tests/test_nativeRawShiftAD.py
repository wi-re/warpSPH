"""Raw delta-shift inherited corrected-kernel reverse and native classic JVP."""
from dataclasses import replace
import os,math
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.shifting.wp_deltaShiftRaw import computeDeltaShiftRawWarp
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close


def case(dim=2,alias=False,correction=True):
    ctx,v,states,_=cover_case(dim,alias)
    def run(v,backend='native',adjacency='fixture',properties=None,R=.2,n=4,W0=1.3):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeDeltaShiftRawWarp(q,ctx.properties if properties is None else properties,d,R,n,W0,referenceParticles=r,adjacency=a,crkState=sph.CRKState(*v[10:14]) if correction else None,renormalizationState=v[14],gradHState=(v[15],v[16]),queryVolumes=v[17],referenceVolumes=v[18])
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def equation(v,ctx,alias=False,correction=True,R=.2,n=4,W0=1.3):
    D=ctx.domain.dim;x=v[0];y=x if alias else v[1];h=v[2];hr=h if alias else v[3];mr=v[4] if alias else v[5];rho=v[6];rr=rho if alias else v[7];length=v[9]-v[8];result=[]
    def kernel(dx,H):
        z=dx.norm()/H;t=(1-z).clamp(0,1);power=3 if D==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[D-1]
        return C*t**power*(1+power*z)/H**D,(-C*power*(power+1)*t**(power-1)/H**(D+2))*dx
    for i in range(len(x)):
        total=x[i]*0
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            if i==j:continue
            raw=x[i]-y[j];dx=torch.where(ctx.domain.periodic,raw-length*torch.floor(raw/length+.5).detach(),raw);radius=dx.norm();mode=ctx.properties.supportMode
            H=h[i] if mode==sph.SupportScheme.Gather else hr[j] if mode==sph.SupportScheme.Scatter else (h[i]+hr[j])/2 if mode==sph.SupportScheme.MeanSymmetric else torch.fmax(h[i],hr[j])
            if bool(radius>H):continue
            if mode in (sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric):
                wa,ga=kernel(dx,h[i]);wb,gb=kernel(dx,hr[j]);W,G=(wa+wb)/2,(ga+gb)/2
            else:W,G=kernel(dx,H)
            if correction:
                A,B,GA,GB=v[10:14];dot=1+(B[i]*dx).sum();G=A[i]*W*B[i]+A[i]*dot*G+dot*W*GA[i]+A[i]*W*(GB[i]@dx);W=A[i]*dot*W
            total=total+.5*mr[j]/(rho[i]+rr[j])*(1+R*(W/W0)**n)*G
        result.append(total)
    return torch.stack(result)


def compare(v,run,oracle=None,categories=False,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw);close(a,b)
        seed=torch.linspace(.2,.9,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a) if weighted else torch.ones_like(a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'role {k}: {e}') from e
        if oracle is not None:
            z=oracle(v);close(a,z)
            for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw)).tangent
        if all(torch.isfinite(x).all() for x in ga):close((j*seed).sum(),sum((g*d).sum() for g,d in zip(ga,t)))
        if not categories:assert all(torch.isfinite(x).all() for x in (*ga,*gb))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,oracle=lambda x:equation(x,ctx,alias))


@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_modes(support):
    ctx,v,states,run=case(1+list(sph.SupportScheme).index(support)%3);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,oracle=lambda x:equation(x,ctx))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_laws(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
def test_actual_reverse_forward_gradcheck(dim,correction):
    ctx,v,states,run=case(dim,correction=correction)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_directionality_and_ignored_fields(direction):
    ctx,v,states,run=case();ctx.query.kinds.copy_(torch.arange(7,device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(11,device=v[0].device)%3)
    with torch.no_grad():
        v[4].fill_(float('nan'))
        for k in range(14,19):v[k].fill_(float('nan'))
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,1.])
def test_kernel_boundary_and_zero_adjoint_reverse(kernel,separation):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].zero_();v[1][1,0]=separation;v[2].fill_(1);v[3].fill_(1)
    props=replace(ctx.properties,kernel=kernel);compare(v,run,properties=props,categories=True)
    y=run(v,properties=props);seed=torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype)
    for x,z in zip(bars(y,v,seed),bars(run(v,backend='warp',properties=props),v,seed)):close(x,z)


@pytest.mark.parametrize('branch',['outside','self','empty','zero_density','density_cancel','nan_mass','nan_rho','zero_h','negative_h','nan_h','nan_x','inf_x'])
def test_admission_and_singular_fields(branch):
    ctx,v,states,run=case();ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].fill_(.1);v[2].fill_(1);v[3].fill_(1)
        if branch=='outside':v[1][1].fill_(2.)
        if branch=='self':a.paddedJ[0]=0
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='zero_density':v[6].zero_();v[7].zero_()
        if branch=='density_cancel':v[6].fill_(1);v[7].fill_(-1)
        if branch=='nan_mass':v[5].fill_(float('nan'))
        if branch=='nan_rho':v[7].fill_(float('nan'))
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch]);v[3].copy_(v[2][0].expand_as(v[3]))
        if branch in ('nan_x','inf_x'):v[1][1,0]=float('nan') if branch=='nan_x' else float('inf')
    compare(v,run,categories=True)


@pytest.mark.parametrize('R,n,W0',[(0.,4,1.3),(.2,0,1.3),(.2,1,1.3),(.2,-1,1.3),(.2,4,0.),(.2,4,-1.3),(0.,4,0.)])
def test_tensile_scalar_parameters_and_unpruned_zero(R,n,W0):
    ctx,v,states,run=case();compare(v,run,R=R,n=n,W0=W0,categories=True)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,oracle=lambda v:equation(v,ctx));old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[0])) for _ in range(2)]
        for x,y in zip(*g):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_supplied_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)




@pytest.mark.parametrize('dim',[2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim)
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        with torch.no_grad():fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
        original=run;run=lambda values:original(values,adjacency=fixed)
    direction=tuple(x.detach().cos()*.001 for x in v)
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[0].add_(.0001)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_first_order_and_float_guards():
    ctx,v,states,run=case();g=torch.autograd.grad(run(v).sum(),v,create_graph=True,allow_unused=True);assert all(x is None or not x.requires_grad for x in g)
    bad=list(v);bad[0]=bad[0].to(torch.float16)
    with pytest.raises((ValueError,TypeError,RuntimeError),match='float32|float64|dtype'):run(tuple(bad))


def test_actual_wendland_calibration():
    ctx,v,states,run=case();compare(v,run,properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))




@pytest.mark.parametrize('row_start',[1,3,6])
def test_direct_owned_global_self_reverse_and_jvp(row_start):
    from warpSPH.modules.shifting.native.nt_shift import _raw
    ctx,v,states,public=case(correction=False);reference=public
    def run(values,backend='native'):
        # The reference uses local i==j; relabel CSR references and query-row
        # ownership explicitly by comparing an owned native slice to full rows.
        if backend=='warp':return reference(values,backend='warp')[row_start:]
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return _raw(sph.SPHContext(q,ctx.properties,d,a,r,sph.Corrections()),dict(rowStart=row_start,R=.2,n=4,W0=1.3))
    compare(v,run)


def test_saved_geometry_version_and_mixed_product_guard():
    ctx,v,states,run=case();y=run(v)
    with torch.no_grad():v[0].add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[0]=torch.autograd.forward_ad.make_dual(v[0],torch.ones_like(v[0])*.001);y=run(tuple(values))
        with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(y.sum(),v,allow_unused=True)




@pytest.mark.parametrize('dim',[2,3])
def test_public_surface_restriction_and_cap_composition(dim):
    from warpSPH.modules.shifting.wrapper import _restrictSurfaceShift,_lambdaGateShift,_capAndClampShift
    ctx,v,states,raw=case(dim);inF=torch.arange(len(v[0]),device=v[0].device)%2==0
    kinds=torch.zeros(len(v[0]),device=v[0].device,dtype=torch.int32);kinds[-1]=1
    def run(values,**kw):
        update=raw(values,**kw)*.001;normal=torch.nn.functional.normalize(values[0]+.1,dim=-1)
        update=_restrictSurfaceShift(update,normal,inF,.7)
        gates=torch.stack((values[2],values[2]*1.1),-1)
        update=_lambdaGateShift(update,gates,inF,.5,1.)
        return _capAndClampShift(update,values[0].sin()+.2,kinds,.2,.01,.1)
    compare(v,run)
    g=bars(run(v),v,torch.ones_like(v[0]));assert g[5].abs().max()>0


@pytest.mark.parametrize('factor',[0.,float('nan'),float('inf')])
def test_invalid_normalization_rejected(factor,monkeypatch):
    import importlib
    monkeypatch.setattr(importlib.import_module('warpSPHCore.util.latticeDensity'),'latticeDensityFactor',lambda *a,**kw:factor)
    monkeypatch.setattr(importlib.import_module('warpSPHCore.autograd.arg_extract'),'latticeDensityFactor',lambda *a,**kw:factor)
    ctx,v,states,run=case()
    for backend in ('native','warp'):
        with pytest.raises(ValueError,match='finite and positive'):run(v,backend,properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))


@pytest.mark.parametrize('winding',[False,True])
def test_periodic_winding_and_zero_bound_directions(winding):
    ctx,v,states,run=case();ctx.domain.periodic.fill_(True)
    with torch.no_grad():v[0].fill_(.2);v[1].fill_(.4 if not winding else .9);v[2].fill_(2);v[3].fill_(2)
    compare(v,run,oracle=lambda x:equation(x,ctx))
    if not winding:
        directions=[torch.zeros_like(x) for x in v];directions[8].fill_(float('nan'));directions[9].fill_(float('nan'))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)))).tangent
        assert j is not None and not j.count_nonzero()
