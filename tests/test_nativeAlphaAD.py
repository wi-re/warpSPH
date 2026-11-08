"""Incompressible alpha: row-squared sum, static reaction and native products."""
from dataclasses import replace
import os,math
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.incompressible.wp_alpha import computeAlphaWarp
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close


def case(dim=2,alias=False,correction=True):
    ctx,base,states,_=cover_case(dim,alias)
    values=(*base,(base[2]*.1+.2).detach().requires_grad_(),(base[3]*.1+.3).detach().requires_grad_())
    ctx.reference.kinds.copy_(torch.arange(len(ctx.reference.kinds),device=base[0].device)%2)
    def run(v,backend='native',properties=None,adjacency='fixture',reaction=True):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency;p=ctx.properties if properties is None else properties
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeAlphaWarp(q,p,d,queryApparentAreas=v[19],referenceApparentAreas=None if alias else v[20],includeBoundaryReaction=reaction,queryVolumes=v[17],referenceVolumes=v[18],adjacency=a,referenceParticles=r,crkState=sph.CRKState(*v[10:14]) if correction else None,gradHState=(v[15],v[16]),renormalizationState=v[14] if correction else None)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx,values,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))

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
            for k,(x,y) in enumerate(zip(ga,bars(z,v,seed))):
                try:close(x,y)
                except AssertionError as e:raise AssertionError(f'oracle role {k}: {e}') from e
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw)).tangent
        assert j is not None
        if all(torch.isfinite(x).all() for x in ga):close((j*seed).sum(),sum((g*d).sum() for g,d in zip(ga,t)))
        if not categories:assert all(torch.isfinite(x).all() for x in (*ga,*gb))


def equation(v,ctx,alias=False,correction=True):
    D=ctx.domain.dim;x=v[0];y=x if alias else v[1];h=v[2];hr=h if alias else v[3];mr=v[4] if alias else v[5];area=v[19];ar=area if alias else v[20];length=v[9]-v[8];result=[]
    def kernel(dx,H):
        z=dx.norm()/H;t=(1-z).clamp(0,1);power=3 if D==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[D-1]
        return C*t**power*(1+power*z)/H**D,(-C*power*(power+1)*t**(power-1)/H**(D+2))*dx
    for i in range(len(x)):
        total=x[i]*0;B=area[i]*0;start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            raw=x[i]-y[j];dx=torch.where(ctx.domain.periodic,raw-length*torch.floor(raw/length+.5).detach(),raw);mode=ctx.properties.supportMode
            H=h[i] if mode==sph.SupportScheme.Gather else hr[j] if mode==sph.SupportScheme.Scatter else (h[i]+hr[j])/2 if mode==sph.SupportScheme.MeanSymmetric else torch.fmax(h[i],hr[j])
            if mode in (sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric):
                wa,ga=kernel(dx,h[i]);wb,gb=kernel(dx,hr[j]);W,G=(wa+wb)/2,(ga+gb)/2
            else:W,G=kernel(dx,H)
            if correction:
                A,Bv,GA,GB=v[10:14];poly=1+(Bv[i]*dx).sum();G=A[i]*W*Bv[i]+A[i]*poly*G+poly*W*GA[i]+A[i]*W*(GB[i]@dx);G=v[14][i]@G
            total=total+ar[j]*G
            if ctx.reference.kinds[j]==0:B=B+ar[j]*ar[j]/mr[j]*G.square().sum()
        result.append(area[i]/v[4][i]*total.square().sum()+area[i]*B)
    return torch.stack(result)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,oracle=lambda x:equation(x,ctx,alias))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
def test_actual_reverse_forward_gradcheck(dim,correction):
    ctx,v,states,run=case(dim,correction=correction)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_modes(support):
    ctx,v,states,run=case(1+list(sph.SupportScheme).index(support)%3);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,oracle=lambda x:equation(x,ctx))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_laws(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_directionality_and_ignored_fields(direction):
    ctx,v,states,run=case();ctx.query.kinds.copy_(torch.arange(7,device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(11,device=v[0].device)%3)
    with torch.no_grad():
        v[6].fill_(float('nan'));v[7].fill_(float('nan'))
        for k in range(15,19):v[k].fill_(float('nan'))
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


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,oracle=lambda v:equation(v,ctx));old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[19])) for _ in range(2)]
        for x,y in zip(*g):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[2,3])
def test_capture_primal_reverse_and_jvp(dim,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim)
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


def test_saved_geometry_version_and_mixed_product_guard():
    ctx,v,states,run=case();y=run(v)
    with torch.no_grad():v[0].add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[0]=torch.autograd.forward_ad.make_dual(v[0],torch.ones_like(v[0])*.001);y=run(tuple(values))
        with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(y.sum(),v,allow_unused=True)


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


@pytest.mark.parametrize('branch',['outside','self','empty','zero_qmass','zero_rmass','zero_area','nan_area','zero_h','negative_h','nan_h','nan_x','inf_x','empty_qpole','excluded_qpole','static_zero_mass','static_nan_mass'])
def test_admission_singular_masses_and_static_dead_replay(branch):
    ctx,v,states,run=case();ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].fill_(.1);v[2].fill_(1);v[3].fill_(1);ctx.reference.kinds.zero_()
        if branch=='outside':v[1][1].fill_(2.)
        if branch=='self':a.paddedJ[0]=0
        if branch in ('empty','empty_qpole'):a.numNeighbors.zero_()
        if branch in ('zero_qmass','empty_qpole','excluded_qpole'):v[4].zero_()
        if branch in ('zero_rmass','static_zero_mass'):v[5].zero_()
        if branch=='zero_area':v[19].zero_();v[20].zero_()
        if branch=='nan_area':v[20].fill_(float('nan'))
        if branch=='static_nan_mass':v[5].fill_(float('nan'))
        if branch.startswith('static_'):ctx.reference.kinds.fill_(1)
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch]);v[3].copy_(v[2][0].expand_as(v[3]))
        if branch in ('nan_x','inf_x'):v[1][1,0]=float('nan') if branch=='nan_x' else float('inf')
        if branch=='excluded_qpole':ctx.query.kinds.fill_(1)
    props=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid) if branch=='excluded_qpole' else ctx.properties
    compare(v,run,properties=props,categories=True)
    if branch.startswith('static_'):
        # The discarded reaction is replayed in reverse, but has no JVP.
        with torch.autograd.forward_ad.dual_level():
            z=[x.detach() for x in v];z[5]=torch.autograd.forward_ad.make_dual(z[5],torch.ones_like(z[5]));t=torch.autograd.forward_ad.unpack_dual(run(tuple(z))).tangent
        assert t is not None and not t.count_nonzero()


@pytest.mark.parametrize('dim',[1,2,3])
def test_legacy_boundary_reaction_flag_is_ignored(dim):
    ctx,v,states,run=case(dim)
    compare(v,run,reaction=False,oracle=lambda x:equation(x,ctx))
    close(run(v,reaction=False),run(v,reaction=True))


@pytest.mark.parametrize('role',[0,2,4,5,8,10,11,12,13,14,19,20])
def test_single_input_reverse_and_native_direction(role):
    ctx,v,states,run=case();a=run(v,backend='warp');seed=torch.linspace(.2,.9,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a);reference=bars(a,v,seed)[role]
    selected=tuple(x.detach().requires_grad_(k==role) for k,x in enumerate(v));out=run(selected);got=torch.autograd.grad(out,selected[role],seed,allow_unused=True)[0];close(torch.zeros_like(reference) if got is None else got,reference)
    direction=v[role].detach().cos()*.001
    with torch.autograd.forward_ad.dual_level():
        values=list(x.detach() for x in v);values[role]=torch.autograd.forward_ad.make_dual(values[role],direction);tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    close((tangent*seed).sum(),(reference*direction).sum())


@pytest.mark.parametrize('row_start',[1,3,6])
def test_direct_owned_corrections_masses_and_areas(row_start):
    from warpSPH.modules.incompressible.native.nt_alpha import launch
    ctx,v,states,reference=case()
    def run(values,backend='native'):
        if backend=='warp':return reference(values,backend='warp')[row_start:]
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        corrections=sph.Corrections(crk=sph.CRKState(*(z[row_start:] for z in values[10:14])),renorm=values[14][row_start:])
        return launch(sph.SPHContext(q,ctx.properties,d,a,r,corrections),dict(queryApparentAreas=values[19][row_start:],referenceApparentAreas=values[20]))
    compare(v,run)


def test_explicit_csr_scope_rejects_grid_and_implicit_search():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case();q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    for adjacency in (None,grid):
        with pytest.raises(NotImplementedError,match='per-cell squared-sum'):run(v,adjacency=adjacency)
