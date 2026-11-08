"""Sampling delta shift: spacing kernel, volume weighting and unused reverse work."""
from dataclasses import replace
from ctypes import c_float
import os,math
import pytest,torch
import warpSPHCore as sph
from warpSPH.sample.wp_deltaShift import computeDeltaShiftWarp
from test_nativeSurfaceCoverAD import case as cover_case
from _liu_contract import close


def case(dim=2,alias=False,correction=True,volume=False,weighted=False,renorm=True,mass_scale=.1):
    ctx,v,states,_=cover_case(dim,alias)
    # This fixture also determines a particle spacing. The force fixture
    # masses near unity put W0 at its pole; use volumes of order1/N here.
    # Original high-gain masses remain in the pinned cancellation controls.
    with torch.no_grad():v[4].mul_(mass_scale);v[5].mul_(mass_scale)
    def run(v,backend='native',adjacency='fixture',properties=None,R=.2,n=4,rho0=1.,CFL=.1,computeMach=False,c_max=.1,dx=.01):
        q,r,d=states(v);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeDeltaShiftWarp(q,ctx.properties if properties is None else properties,d,R=R,n=n,rho0=rho0,CFL=CFL,computeMach=computeMach,c_max=c_max,dx=dx,volumeWeighted=weighted,referenceParticles=r,adjacency=a,crkState=sph.CRKState(*v[10:14]) if correction else None,renormalizationState=v[14] if renorm else None,gradHState=(v[15],v[16]),queryVolumes=v[17] if volume else None,referenceVolumes=v[18] if volume else None)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def compare(v,run,oracle=None,categories=False,**kw):
    for weighted in (False,True):
        a,b=run(v,**kw),run(v,backend='warp',**kw);close(a,b)
        seed=torch.linspace(.2,.9,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a) if weighted else torch.ones_like(a)
        ga,gb=bars(a,v,seed),bars(b,v,seed)
        config=getattr(run,'roundoff',None);hp=None
        if config and v[0].dtype==torch.float32:
            from _sample_shift_roundoff import products
            hp=products(v,config['ctx'],seed,**config['options'])
        for k,(x,y) in enumerate(zip(ga,gb)):
            mask=torch.zeros_like(x,dtype=torch.bool)
            if hp is not None:
                if config.get('alias_positions') and k==0:mask.fill_(True)
                if config.get('reference_support') and k==3:mask[2]=True
            try:
                close(x[~mask],y[~mask])
                if mask.any():
                    for actual in (x,y):assert bool(((actual.double()[mask]-hp['exact'][k][mask]).abs()<=hp['bound'][k][mask]).all())
            except AssertionError as e:raise AssertionError(f'role {k}: {e}') from e
        if oracle is not None:
            z=oracle(v);close(a,z)
            for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():j=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t)),**kw)).tangent
        if all(torch.isfinite(x).all() for x in ga):close((j*seed).sum(),sum((g*d).sum() for g,d in zip(ga,t)))
        if not categories:assert all(torch.isfinite(x).all() for x in (*ga,*gb))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('weighted',[False,True])
@pytest.mark.parametrize('volume',[False,True])
def test_scalar_weighted_reverse_jvp(dim,weighted,volume):
    ctx,v,states,run=case(dim,weighted=weighted,volume=volume);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
def test_actual_reverse_forward_gradcheck(dim,correction):
    ctx,v,states,run=case(dim,correction=correction)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('alias',[True])
@pytest.mark.parametrize('dim',[1,2,3])
def test_self_alias_and_renormalization_options(alias,dim):
    for correction,renorm in ((False,False),(True,False),(True,True)):
        ctx,v,states,run=case(dim,alias,correction=correction,weighted=True,volume=True,renorm=renorm)
        # A shared position leaf combines opposing query/reference reductions.
        # Verify this pinned CPU3D position product against the independent
        # unsigned-path bound; every other role keeps the smooth budget.
        if dim==3 and os.environ.get('WARPSPH_TEST_DEVICE','cpu')=='cpu':
            run.roundoff=dict(ctx=ctx,alias_positions=True,options=dict(alias=True,weighted=True,volume=True,correction=correction,renorm=renorm))
        compare(v,run)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_all_support_modes(support):
    ctx,v,states,run=case(1+list(sph.SupportScheme).index(support)%3,weighted=True,volume=True);ctx.properties=replace(ctx.properties,supportMode=support)
    compare(v,run)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_laws(kernel):
    k=list(sph.KernelFunctions).index(kernel);ctx,v,states,run=case(1+k%3,weighted=bool(k%2),volume=bool(k%3));compare(v,run,properties=replace(ctx.properties,kernel=kernel),categories=True)


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_all_directionality_masks(direction):
    ctx,v,states,run=case();ctx.query.kinds.copy_(torch.arange(7,device=v[0].device)%3);ctx.reference.kinds.copy_(torch.arange(11,device=v[0].device)%3)
    with torch.no_grad():v[4].fill_(float('nan'));v[15].fill_(float('nan'));v[16].fill_(float('nan'))
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


@pytest.mark.parametrize('weighted',[False,True])
@pytest.mark.parametrize('volume',[False,True])
@pytest.mark.parametrize('pole',['reference_zero','density_cancel'])
def test_unused_density_and_apparent_volume_reverse(weighted,volume,pole):
    ctx,v,states,run=case(weighted=weighted,volume=volume)
    with torch.no_grad():v[6].fill_(1.);v[7].fill_(0. if pole=='reference_zero' else -1.)
    compare(v,run,categories=True)
    y=run(v);seed=torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype)
    for x,z in zip(bars(y,v,seed),bars(run(v,backend='warp'),v,seed)):close(x,z)


@pytest.mark.parametrize('CFL,computeMach,c_max',[(float('inf'),False,.1),(float('nan'),False,.1),(0.,True,float('inf')),(.1,True,float('nan')),(float('inf'),True,0.),(.1,False,float('nan'))])
def test_unused_controller_scale_reverse(CFL,computeMach,c_max):
    ctx,v,states,run=case();compare(v,run,CFL=CFL,computeMach=computeMach,c_max=c_max,categories=True)
    close(run(v,CFL=CFL,computeMach=computeMach,c_max=c_max),run(v))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,1.])
def test_kernel_boundary_and_zero_adjoint_reverse(kernel,separation):
    k=list(sph.KernelFunctions).index(kernel);ctx,v,states,run=case(1+k%3,weighted=bool(k%2));ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].zero_();v[1][1,0]=separation;v[2].fill_(1);v[3].fill_(1)
    props=replace(ctx.properties,kernel=kernel);compare(v,run,properties=props,categories=True)
    y=run(v,properties=props);seed=torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype)
    for x,z in zip(bars(y,v,seed),bars(run(v,backend='warp',properties=props),v,seed)):close(x,z)


def equation(v,ctx,weighted=False,volume=False,correction=True,renorm=True,R=.2,rho0=1.):
    R=c_float(R).value;rho0=c_float(rho0).value;D=ctx.domain.dim;x,y,h,hr=v[:4];length=v[9]-v[8];C=(1.25,7/math.pi,21/(2*math.pi))[D-1];ks=(1.620185,1.897367,1.936492)[D-1];power=3 if D==1 else 4
    def shape(q):return (1-q).clamp(0,1)**power*(1+power*q)
    def kernel(dx,H):
        radius=dx.norm();q=radius/H
        if bool(q>1):return H*0,dx*0
        return C*shape(q)/H**D,(-C*power*(power+1)*(1-q).clamp(0,1)**(power-1)/H**(D+2))*dx
    result=[]
    for i in range(len(x)):
        total=x[i]*0;start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            raw=x[i]-y[j];dx=torch.where(ctx.domain.periodic,raw-length*torch.floor(raw/length+.5).detach(),raw);mode=ctx.properties.supportMode
            H=h[i] if mode==sph.SupportScheme.Gather else hr[j] if mode==sph.SupportScheme.Scatter else (h[i]+hr[j])/2 if mode==sph.SupportScheme.MeanSymmetric else (h[i] if bool((h[i]>hr[j]).detach()) else hr[j])
            if mode in (sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric):
                wa,ga=kernel(dx,h[i]);wb,gb=kernel(dx,hr[j]);W,G=(wa+wb)/2,(ga+gb)/2
            else:W,G=kernel(dx,H)
            if correction:
                A,B,GA,GB=v[10:14];dot=1+(B[i]*dx).sum();G=A[i]*W*B[i]+A[i]*dot*G+dot*W*GA[i]+A[i]*W*(GB[i]@dx);W=A[i]*dot*W
            if renorm:G=v[14][i]@G
            W0=C*shape((v[5][j]/rho0)**(1/D)/ks/H)/H**D
            weight=(v[18][j] if volume else v[5][j]/v[7][j]) if weighted else .5*v[5][j]/(v[6][i]+v[7][j])
            total=total+(1+R*(W/W0)**4)*weight*G
        result.append(total)
    return torch.stack(result)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('weighted',[False,True])
def test_independent_equation_and_fp32_scalar_abi(dim,weighted):
    ctx,v,states,run=case(dim,weighted=weighted,volume=True);R=.234567891;rho0=.913456789
    compare(v,run,oracle=lambda x:equation(x,ctx,weighted,True,R=R,rho0=rho0),R=R,rho0=rho0)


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


@pytest.mark.parametrize('row_start',[1,3,6])
def test_direct_owned_global_rows_include_self(row_start):
    from warpSPH.modules.shifting.native.nt_shift import _sample
    ctx,v,states,public=case(correction=False,renorm=False)
    def run(values,backend='native'):
        if backend=='warp':return public(values,'warp')[row_start:]
        q,r,d=states(values);q=replace(q,positions=q.positions[row_start:],supports=q.supports[row_start:],masses=q.masses[row_start:],densities=q.densities[row_start:],kinds=q.kinds[row_start:]);a=ctx.adjacency;a=replace(a,edgeOffsets=a.edgeOffsets[row_start:],numNeighbors=a.numNeighbors[row_start:],numRows=len(q.supports))
        return _sample(sph.SPHContext(q,ctx.properties,d,a,r,sph.Corrections()),dict(rowStart=row_start,R=.2,n=4,rho0=1.,CFL=.1,computeMach=False,c_max=.1))
    compare(v,run)


def test_primal_tensor_controller_is_not_read_back(monkeypatch):
    ctx,v,states,run=case();v=tuple(x.detach() for x in v);controller=v[0].new_tensor(.31);original=torch.Tensor.__float__
    def checked(value):
        if value is controller:raise AssertionError('unused primal c_max read back to host')
        return original(value)
    monkeypatch.setattr(torch.Tensor,'__float__',checked)
    close(run(v,computeMach=True,c_max=controller),run(v,computeMach=True,c_max=.31))


@pytest.mark.parametrize('dim',[2,3])
def test_public_michel_composition_reverse_and_jvp(dim,monkeypatch):
    from types import SimpleNamespace
    from warpSPH.modules.shifting import michel
    ctx,v,states,raw=case(dim,alias=True)
    v=(*v,(v[0].detach().sin()*.3).requires_grad_())
    import warpSPH.modules.analyticBoundary as walls
    monkeypatch.setattr(walls,'resolveWall',lambda *a,**kw:None)
    cfg=SimpleNamespace(dx=.1,kernel=ctx.properties.kernel)
    scheme=SimpleNamespace(fluid=SimpleNamespace(restDensity=1.),shiftProperties=SimpleNamespace(iterations=1))
    def run(values,backend='native'):
        q,r,d=states(values);q.velocities=values[19]
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:
            delta,_,velocity=michel.computeMichelShift(q,cfg,scheme,d,ctx.adjacency,.2,.01,returnVelocity=True)
            return delta.sum(-1)+velocity.sum(-1)
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    compare(v,run)



@pytest.mark.parametrize('branch',['empty','outside','self','zero_h','negative_h','nan_h','nan_x','inf_x','zero_mass','negative_mass','spacing_outside','zero_rho0','negative_rho0'])
def test_admitted_singular_spacing_and_support(branch):
    ctx,v,states,run=case();ctx.domain.periodic.zero_();a=ctx.adjacency;rho0=1.
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].fill_(.1);v[2].fill_(1);v[3].fill_(1)
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='outside':v[1][1].fill_(2.)
        if branch=='self':a.paddedJ[0]=0;v[1][0].zero_()
        if branch in ('zero_h','negative_h','nan_h'):v[2].fill_({'zero_h':0.,'negative_h':-1.,'nan_h':float('nan')}[branch]);v[3].copy_(v[2][0].expand_as(v[3]))
        if branch in ('nan_x','inf_x'):v[1][1,0]=float('nan') if branch=='nan_x' else float('inf')
        if branch in ('zero_mass','negative_mass'):v[5].fill_(0. if branch=='zero_mass' else -.1)
        if branch=='spacing_outside':v[5].fill_(9.)
        if branch in ('zero_rho0','negative_rho0'):rho0=0. if branch=='zero_rho0' else -1.
    compare(v,run,rho0=rho0,categories=True)


@pytest.mark.parametrize('pole',['alias','mean'])
def test_pinned_cpu32_spacing_cancellation(pole):
    # Preserve the original force-fixture masses instead of replacing this
    # difficult observation with a better-conditioned ordinary sample.
    if sph.get_torch_precision()!=torch.float32 or os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cpu':pytest.skip('Pinned CPU FP32 arithmetic observation')
    for correction,renorm in (((False,False),(True,False),(True,True)) if pole=='alias' else ((True,True),)):
        ctx,v,states,run=case(3,alias=pole=='alias',weighted=True,volume=True,correction=correction,renorm=renorm,mass_scale=1.)
        if pole=='mean':ctx.properties=replace(ctx.properties,supportMode=sph.SupportScheme.MeanSymmetric)
        run.roundoff=dict(ctx=ctx,alias_positions=pole=='alias',reference_support=pole=='mean',options=dict(alias=pole=='alias',weighted=True,volume=True,correction=correction,renorm=renorm))
        compare(v,run)


@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Poly6,sph.KernelFunctions.Wendland2])
def test_spacing_shape_outside_support_is_evaluated_directly(kernel):
    ctx,v,states,run=case(correction=False,renorm=False);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1;v[0].zero_();v[1].fill_(.1);v[2].fill_(1);v[3].fill_(1);v[5].fill_(9.)
    compare(v,run,properties=replace(ctx.properties,kernel=kernel),categories=kernel==sph.KernelFunctions.Wendland2)
    if kernel==sph.KernelFunctions.Poly6:assert run(v,properties=replace(ctx.properties,kernel=kernel)).isfinite().all()
