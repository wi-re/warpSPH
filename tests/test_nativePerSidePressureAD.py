"""Per-side pressure/work: shared query factor and grouped kernel products."""
from dataclasses import replace
import os,math
import pytest,torch
import warpSPHCore as sph
from warpSPHCore.autograd.operator_spec import launchOperator
from warpSPH.modules.pressure.wp_perSidePressure import _PER_SIDE,computePerSidePressureWarp
from test_nativeCRKOperators import fixture
from _liu_contract import close


def case(dim=2,omega=True,alias=False):
    ctx,e=fixture(dim,sph.get_torch_precision(),equal=alias);q,r=ctx.query,ctx.reference
    values=tuple(x.detach().clone().requires_grad_() for x in (q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,ctx.domain.min,ctx.domain.max,e['queryVelocities'],e['referenceVelocities'],e['queryPressures'],e['referencePressures'],q.supports*.7+.3,r.supports*.8+.2))
    def states(v):
        q=replace(ctx.query,positions=v[0],supports=v[2],masses=v[4],densities=v[6]);r=q if alias else replace(ctx.reference,positions=v[1],supports=v[3],masses=v[5],densities=v[7]);return q,r,replace(ctx.domain,min=v[8],max=v[9])
    def run(v,backend='native',properties=None,adjacency='fixture',public=False):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency;p=ctx.properties if properties is None else properties
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        extras=dict(queryVelocities=v[10],referenceVelocities=v[10] if alias else v[11],queryPressures=v[12],referencePressures=v[12] if alias else v[13],queryOmegas=v[14],referenceOmegas=v[14] if alias else v[15],useOmega=omega)
        try:
            if public:
                assert alias;q.velocities=v[10];q.pressures=v[12]
                return computePerSidePressureWarp(q,p,d,adjacency=a,queryOmegas=v[14] if omega else None)
            context=sph.SPHContext(q,p,d,a,r,sph.Corrections())
            if backend=='warp':return launchOperator(_PER_SIDE,context,**extras)
            from warpSPH.modules.pressure.native.nt_perSide import launch
            return launch(context,**extras)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx,values,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def equation(v,ctx,alias=False,omega=True):
    D=ctx.domain.dim;x=v[0];y=x if alias else v[1];h=v[2];hr=h if alias else v[3];mr=v[4] if alias else v[5];rho=v[6];rr=rho if alias else v[7];rv=v[10] if alias else v[11];P=v[12];Pr=P if alias else v[13];O=v[14] if omega else torch.ones_like(P);Or=(O if alias else v[15]) if omega else torch.ones_like(Pr);length=v[9]-v[8];acc=[];rates=[]
    def gradient(dx,H):
        z=dx.norm()/H;t=(1-z).clamp(0,1);power=3 if D==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[D-1]
        return (-C*power*(power+1)*t**(power-1)/H**(D+2))*dx
    for i in range(len(x)):
        a=x[i]*0;work=rho[i]*0;fi=P[i]/(O[i]*rho[i]*rho[i]);start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            if i==j:continue
            raw=x[i]-y[j];dx=torch.where(ctx.domain.periodic,raw-length*torch.floor(raw/length+.5).detach(),raw)
            Gi=gradient(dx,h[i]);Gj=gradient(dx,hr[j]);fj=Pr[j]/(Or[j]*rr[j]*rr[j])
            a=a-mr[j]*(fi*Gi+fj*Gj);work=work+mr[j]*((v[10][i]-rv[j])*Gi).sum()
        acc.append(a);rates.append(fi*work)
    return torch.stack(acc),torch.stack(rates)


def compare(v,run,oracle=None,categories=False,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw)
        for x,y in zip(a,b):close(x,y)
        seed=tuple(torch.linspace(.2,.9,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            try:close(x,y)
            except AssertionError as e:raise AssertionError(f'role {k}: {e}') from e
        if oracle is not None:
            z=oracle(v)
            for x,y in zip(a,z):close(x,y)
            for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw))
        assert all(x is not None for x in j)
        if all(torch.isfinite(x).all() for x in ga):close(sum((x*s).sum() for x,s in zip(j,seed)),sum((g*d).sum() for g,d in zip(ga,t)))
        if not categories:assert all(torch.isfinite(x).all() for x in (*ga,*gb))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('omega',[False,True])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_aliases(dim,omega,alias):
    ctx,v,states,run=case(dim,omega,alias);compare(v,run,oracle=lambda x:equation(x,ctx,alias,omega))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('omega',[False,True])
def test_actual_reverse_forward_gradcheck(dim,omega):
    ctx,v,states,run=case(dim,omega)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('omega',[False,True])
def test_public_defaults_and_conservation(dim,omega):
    ctx,v,states,run=case(dim,omega,True);compare(v,run,public=True)
    acceleration,rate=run(v,public=True);close((v[4][:,None]*acceleration).sum(0),torch.zeros_like(v[0][0]));close((v[4]*((v[10]*acceleration).sum(-1)+rate)).sum(),v[4].new_tensor(0))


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
        v[4].fill_(float('nan'))
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,1.])
def test_kernel_boundary_and_zero_adjoint_reverse(kernel,separation):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].zero_();v[1][1,0]=separation;v[2].fill_(1);v[3].fill_(1)
    props=replace(ctx.properties,kernel=kernel);compare(v,run,properties=props,categories=True)
    y=run(v,properties=props);seed=tuple(torch._efficientzerotensor(z.shape,device=z.device,dtype=z.dtype) for z in y)
    for x,z in zip(bars(y,v,seed),bars(run(v,backend='warp',properties=props),v,seed)):close(x,z)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_topology(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,oracle=lambda v:equation(v,ctx));old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,tuple(torch.ones_like(z) for z in run(v))) for _ in range(2)]
        for x,y in zip(*g):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(sum(z.sum() for z in y),v,allow_unused=True)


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
        y=run(v);g=bars(y,v,tuple(torch.ones_like(z) for z in y))
        with torch.autograd.forward_ad.dual_level():tangent=tuple(torch.autograd.forward_ad.unpack_dual(z).tangent for z in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))))
        return *y,*g,*tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[0].add_(.0001)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_first_order_and_float_guards():
    ctx,v,states,run=case();g=torch.autograd.grad(sum(z.sum() for z in run(v)),v,create_graph=True,allow_unused=True);assert all(x is None or not x.requires_grad for x in g)
    bad=list(v);bad[0]=bad[0].to(torch.float16)
    with pytest.raises((ValueError,TypeError,RuntimeError),match='float32|float64|dtype'):run(tuple(bad))


def test_actual_wendland_calibration():
    ctx,v,states,run=case();compare(v,run,properties=replace(ctx.properties,calibrateNormalization=True,n_h=1.3))


def test_saved_geometry_version_and_mixed_product_guard():
    ctx,v,states,run=case();y=run(v)
    with torch.no_grad():v[0].add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(sum(z.sum() for z in y),v,allow_unused=True)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[0]=torch.autograd.forward_ad.make_dual(v[0],torch.ones_like(v[0])*.001);y=run(tuple(values))
        with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(sum(z.sum() for z in y),v,allow_unused=True)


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
        with torch.autograd.forward_ad.dual_level():j=tuple(torch.autograd.forward_ad.unpack_dual(z).tangent for z in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions))))
        assert all(z is not None and not z.count_nonzero() for z in j)


@pytest.mark.parametrize('mode',['acc','work','both'])
@pytest.mark.parametrize('neighbors',[0,1,3,10])
def test_query_factor_work_reduction_pullback(mode,neighbors):
    ctx,v,states,run=case(1);ctx.adjacency.numNeighbors.zero_();ctx.adjacency.numNeighbors[0]=neighbors;ctx.adjacency.paddedJ[:neighbors]=torch.arange(1,neighbors+1,device=v[0].device)
    indices=(0,) if mode=='acc' else (1,) if mode=='work' else (0,1)
    def selected(v,**kw):return tuple(run(v,**kw)[k] for k in indices)
    compare(v,selected,oracle=lambda x:tuple(equation(x,ctx)[k] for k in indices))


@pytest.mark.parametrize('branch',['outside','self','empty','qzero_density','rzero_density','zero_qOmega','zero_rOmega','zero_pressure','nan_mass','nan_rho','zero_h','negative_h','nan_h','nan_x','inf_x','empty_qpole','self_qpole','excluded_qpole'])
def test_admission_singular_factors_and_empty_rows(branch):
    ctx,v,states,run=case();ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].fill_(.1);v[2].fill_(1);v[3].fill_(1)
        if branch=='outside':v[1][1].fill_(2.)
        if branch in ('self','self_qpole'):a.paddedJ[0]=0
        if branch in ('empty','empty_qpole'):a.numNeighbors.zero_()
        if branch in ('qzero_density','empty_qpole','self_qpole','excluded_qpole'):v[6].zero_()
        if branch=='rzero_density':v[7].zero_()
        if branch=='zero_qOmega':v[14].zero_()
        if branch=='zero_rOmega':v[15].zero_()
        if branch=='zero_pressure':v[12].zero_();v[13].zero_()
        if branch=='nan_mass':v[5].fill_(float('nan'))
        if branch=='nan_rho':v[7].fill_(float('nan'))
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch]);v[3].copy_(v[2][0].expand_as(v[3]))
        if branch in ('nan_x','inf_x'):v[1][1,0]=float('nan') if branch=='nan_x' else float('inf')
        if branch=='excluded_qpole':ctx.query.kinds.fill_(1)
    props=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid) if branch=='excluded_qpole' else ctx.properties
    compare(v,run,properties=props,categories=True)


@pytest.mark.parametrize('row_start',[1,3,6])
def test_direct_owned_global_self_reverse_and_jvp(row_start):
    from warpSPH.modules.pressure.native.nt_perSide import _launch
    ctx,v,states,reference=case()
    def run(values,backend='native'):
        if backend=='warp':return tuple(z[row_start:] for z in reference(values,backend='warp'))
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return _launch(sph.SPHContext(q,ctx.properties,d,a,r,sph.Corrections()),dict(rowStart=row_start,queryVelocities=values[10][row_start:],referenceVelocities=values[11],queryPressures=values[12][row_start:],referencePressures=values[13],queryOmegas=values[14][row_start:],referenceOmegas=values[15],useOmega=True))
    compare(v,run)


def test_disabled_omega_is_an_unused_input():
    ctx,v,states,run=case(omega=False)
    with torch.no_grad():v[14].fill_(float('nan'));v[15].fill_(float('nan'))
    compare(v,run)


@pytest.mark.parametrize('role',list(range(16)))
def test_single_input_reverse_and_native_direction(role):
    ctx,v,states,run=case();a=run(v,backend='warp');seed=tuple(torch.linspace(.2,.9,z.numel(),device=z.device,dtype=z.dtype).reshape_as(z) for z in a);reference=bars(a,v,seed)[role]
    selected=tuple(x.detach().requires_grad_(k==role) for k,x in enumerate(v));out=run(selected)
    got=torch.autograd.grad(out,selected[role],seed,allow_unused=True)[0];close(torch.zeros_like(reference) if got is None else got,reference)
    direction=v[role].detach().cos()*.001
    with torch.autograd.forward_ad.dual_level():
        values=list(x.detach() for x in v);values[role]=torch.autograd.forward_ad.make_dual(values[role],direction)
        tangent=tuple(torch.autograd.forward_ad.unpack_dual(z).tangent for z in run(tuple(values)))
    close(sum((t*s).sum() for t,s in zip(tangent,seed)),(reference*direction).sum())
