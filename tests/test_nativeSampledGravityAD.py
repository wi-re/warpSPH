"""Sampled solid gravity: independent gradient/contact distances and literal gates."""
from dataclasses import replace
import os,math
import pytest,torch
import warpSPHCore as sph
from warpSPH.modules.iisph.wp_sampledGravity import computeIISPHSampledGravityWarp
from warpSPH.modules.iisph.boundaryPressureAcceleration import computeIISPHBoundaryPressureAcceleration
from types import SimpleNamespace
from test_nativeCRKOperators import fixture
from _liu_contract import close


def case(dim=2,alias=False):
    ctx,_=fixture(dim,sph.get_torch_precision(),equal=alias);q,r=ctx.query,ctx.reference
    q.kinds.copy_(torch.arange(len(q.supports),device=q.positions.device)%3);r.kinds.copy_(torch.arange(len(r.supports),device=q.positions.device)%3)
    values=tuple(x.detach().clone().requires_grad_() for x in (q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,ctx.domain.min,ctx.domain.max,r.supports*.1+.1,q.positions+.15,.2+q.positions.cos()*.2))
    def states(v):
        q=replace(ctx.query,positions=v[0],supports=v[2],masses=v[4],densities=v[6]);r=q if alias else replace(ctx.reference,positions=v[1],supports=v[3],masses=v[5],densities=v[7]);return q,r,replace(ctx.domain,min=v[8],max=v[9])
    def run(v,backend='native',properties=None,adjacency='fixture',compose=False,point_alias=False,gravity_alias=False,reference_point_alias=False,public=False):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency;p=ctx.properties if properties is None else properties
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            points=(v[0] if alias else v[1]) if reference_point_alias else v[0] if point_alias else v[11];gravity=v[0] if gravity_alias else v[12]
            if compose:points=points+q.positions*.1;gravity=gravity+q.positions*.2
            if public:
                assert alias
                return computeIISPHBoundaryPressureAcceleration(q,SimpleNamespace(kernel=p.kernel,domain=d),a,v[10],torch.zeros_like(q.positions),None,points,gravity)
            return computeIISPHSampledGravityWarp(q,p,d,restVolumes=v[10],contactPoints=points,gravity=gravity,adjacency=a,referenceParticles=r)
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


def equation(v,ctx,alias=False,compose=False,point_alias=False,gravity_alias=False,reference_point_alias=False):
    D=ctx.domain.dim;x=v[0];y=x if alias else v[1];h=v[2];hr=h if alias else v[3];length=v[9]-v[8];result=[];points=y if reference_point_alias else x if point_alias else v[11];gravity=x if gravity_alias else v[12]
    if compose:points=points+x*.1;gravity=gravity+x*.2
    def displacement(a,b):
        raw=a-b;return torch.where(ctx.domain.periodic,raw-length*torch.floor(raw/length+.5).detach(),raw)
    def gradient(dx,H):
        z=dx.norm()/H;t=(1-z).clamp(0,1);power=3 if D==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[D-1]
        return (-C*power*(power+1)*t**(power-1)/H**(D+2))*dx
    for i in range(len(x)):
        total=x[i]*0
        if ctx.query.kinds[i]!=0:result.append(total);continue
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            if ctx.reference.kinds[j]!=1:continue
            dx=displacement(x[i],y[j]);mode=ctx.properties.supportMode;H=h[i] if mode==sph.SupportScheme.Gather else hr[j] if mode==sph.SupportScheme.Scatter else (h[i]+hr[j])/2 if mode==sph.SupportScheme.MeanSymmetric else torch.fmax(h[i],hr[j]);G=(gradient(dx,h[i])+gradient(dx,hr[j]))/2 if mode in (sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric) else gradient(dx,H)
            total=total-v[10][j]*(gravity[i]*displacement(y[j],points[i])).sum()*G
        result.append(total)
    return torch.stack(result)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,compose=alias,oracle=lambda x:equation(x,ctx,alias,compose=alias))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,states,run=case(dim,alias)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x,compose=alias),v,fast_mode=True,check_forward_ad=True)






@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_modes(support):
    ctx,v,states,run=case(1+list(sph.SupportScheme).index(support)%3);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,oracle=lambda x:equation(x,ctx))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_laws(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,1.])
def test_kernel_boundary_and_zero_adjoint_reverse(kernel,separation):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);ctx.domain.periodic.zero_();ctx.reference.kinds.fill_(1);a=ctx.adjacency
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
    with torch.no_grad():v[0].fill_(.2);v[1].fill_(.4 if not winding else .9);v[2].fill_(2);v[3].fill_(2);v[11].fill_(.2 if winding else .6)
    compare(v,run,oracle=lambda x:equation(x,ctx))
    if not winding:
        directions=[torch.zeros_like(x) for x in v];directions[8].fill_(float('nan'));directions[9].fill_(float('nan'))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)))).tangent
        assert j is not None and not j.count_nonzero()


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_operation_direction_and_state_masses_densities_are_ignored(direction):
    ctx,v,states,run=case()
    with torch.no_grad():
        for k in (4,5,6,7):v[k].fill_(float('nan'))
    properties=replace(ctx.properties,operationMode=direction);compare(v,run,properties=properties,oracle=lambda x:equation(x,ctx))
    close(run(v,properties=properties),run(v))


@pytest.mark.parametrize('role',list(range(13)))
def test_single_input_reverse_and_native_direction(role):
    ctx,v,states,run=case();a=run(v,backend='warp');seed=torch.linspace(.2,.9,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a);reference=bars(a,v,seed)[role]
    selected=tuple(x.detach().requires_grad_(k==role) for k,x in enumerate(v));out=run(selected);got=torch.autograd.grad(out,selected[role],seed,allow_unused=True)[0];close(torch.zeros_like(reference) if got is None else got,reference)
    direction=v[role].detach().cos()*.001
    with torch.autograd.forward_ad.dual_level():
        values=list(x.detach() for x in v);values[role]=torch.autograd.forward_ad.make_dual(values[role],direction);tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    close((tangent*seed).sum(),(reference*direction).sum())


@pytest.mark.parametrize('kind',[-1,0,1,2,3])
def test_exact_fluid_query_and_solid_reference_gates(kind):
    ctx,v,states,run=case();ctx.reference.kinds.fill_(kind);compare(v,run,oracle=lambda x:equation(x,ctx));assert not run(v)[ctx.query.kinds!=0].count_nonzero()
    if kind!=1:assert not run(v).count_nonzero()


@pytest.mark.parametrize('role',[11,12])
@pytest.mark.parametrize('value',[0.,float('nan'),float('inf')])
def test_zero_nonfinite_global_vector_fields(role,value):
    ctx,v,states,run=case()
    with torch.no_grad():v[role].fill_(value)
    compare(v,run,categories=True)


@pytest.mark.parametrize('role',['point_alias','gravity_alias','reference_point_alias'])
def test_global_vector_fields_alias_geometry(role):
    ctx,v,states,run=case();args={role:True};compare(v,run,oracle=lambda x:equation(x,ctx,**args),**args)


@pytest.mark.parametrize('row_start',[1,3,6])
def test_direct_owned_query_geometry_and_global_fields(row_start):
    from warpSPH.modules.iisph.native.nt_sampled_gravity import launch
    ctx,v,states,reference=case()
    def run(values,backend='native'):
        if backend=='warp':return reference(values,backend='warp')[row_start:]
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return launch(sph.SPHContext(q,ctx.properties,d,a,r),dict(zip(('restVolumes','contactPoints','gravity'),values[10:]),rowStart=row_start))
    compare(v,run)


def test_global_fields_unused_nan_tails():
    ctx,v,states,run=case();values=list(v)
    for k in range(10,13):values[k]=torch.cat((v[k].detach(),v[k].new_full((3,*v[k].shape[1:]),float('nan')))).requires_grad_()
    values=tuple(values);compare(values,run,oracle=lambda x:equation(x,ctx));g=bars(run(values),values,torch.ones_like(v[0]))
    for k in range(10,13):assert not g[k][-3:].count_nonzero()


def test_excluded_nan_query_and_global_range_overflow():
    from warpSPH.modules.iisph.native.nt_sampled_gravity import launch
    ctx,v,states,run=case();ctx.query.kinds.fill_(1)
    with torch.no_grad():
        for x in v:x.fill_(float('nan'))
    compare(v,run,categories=True);assert not run(v).count_nonzero();q,r,d=states(v)
    with pytest.raises(RuntimeError,match='global row range overflows'):launch(sph.SPHContext(q,ctx.properties,d,ctx.adjacency,r),dict(zip(('restVolumes','contactPoints','gravity'),v[10:]),rowStart=2**63-1))


@pytest.mark.parametrize('branch',['outside','self','empty','zero_volume','negative_volume','nan_volume','nan_nonwall_volume','zero_h','negative_h','nan_h','nan_x','inf_x'])
def test_admission_and_singular_kernel_volume_fields(branch):
    ctx,v,states,run=case();ctx.domain.periodic.zero_();ctx.reference.kinds.fill_(1);a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].fill_(.1);v[2].fill_(1);v[3].fill_(1);ctx.reference.kinds.fill_(1)
        if branch=='outside':v[1][1].fill_(2.)
        if branch=='self':a.paddedJ[0]=0
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='zero_volume':v[10].zero_()
        if branch=='negative_volume':v[10].fill_(-1.)
        if branch in ('nan_volume','nan_nonwall_volume'):v[10].fill_(float('nan'))
        if branch=='nan_nonwall_volume':ctx.reference.kinds.zero_()
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch]);v[3].copy_(v[2][0].expand_as(v[3]))
        if branch in ('nan_x','inf_x'):v[1][1,0]=float('nan') if branch=='nan_x' else float('inf')
    compare(v,run,categories=True)




def test_duplicate_live_solid_edges_accumulate_primal_and_products():
    ctx,v,states,run=case();a=ctx.adjacency;a.numNeighbors.zero_();a.numNeighbors[0]=2;a.paddedJ[:2]=1
    compare(v,run,oracle=lambda x:equation(x,ctx))
    with torch.no_grad():
        double=run(v);a.numNeighbors[0]=1;single=run(v)
    close(double,2*single);assert single[0].abs().max()>0


@pytest.mark.parametrize('gradient_winding',[False,True])
@pytest.mark.parametrize('contact_winding',[False,True])
def test_independent_periodic_windings(gradient_winding,contact_winding):
    ctx,v,states,run=case();ctx.domain.periodic.fill_(True)
    with torch.no_grad():
        v[0].fill_(.2);v[1].fill_(.9 if gradient_winding else .4);v[11].fill_((.9 if gradient_winding else .4)+(.7 if contact_winding else .2));v[2].fill_(2);v[3].fill_(2)
    compare(v,run,oracle=lambda x:equation(x,ctx))


def test_no_solid_references_do_not_read_nan_query_fields():
    ctx,v,states,run=case();ctx.reference.kinds.zero_()
    with torch.no_grad():
        for x in v:x.fill_(float('nan'))
    compare(v,run,categories=True);assert not run(v).count_nonzero()


def test_public_sampled_boundary_pressure_acceleration_products():
    ctx,v,states,run=case(alias=True);ctx.properties=replace(ctx.properties,supportMode=sph.OperationProperties(kernel=ctx.properties.kernel).supportMode);compare(v,run,public=True,oracle=lambda x:equation(x,ctx,alias=True))
