"""Delta density/scalar diffusion native products and physical-branch contracts."""
from dataclasses import replace
from types import SimpleNamespace
import os,math
import pytest,torch
import warpSPHCore as sph
from warpSPH.enumTypes import DensityDiffusionScheme
from warpSPH.modules.deltaSPH.wp_densityDelta import computeDensityDiffusionDeltaSPH
from test_nativeCRKOperators import fixture
from _liu_contract import close


def case(dim=2,alias=False,correction='all',use_field=False,kernel=None,scheme=DensityDiffusionScheme.deltaSPH):
    ctx,e=fixture(dim,sph.get_torch_precision(),equal=alias);q,r=ctx.query,ctx.reference;qc=ctx.corrections.crk[0]
    if kernel is not None:ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel))
    L=(torch.eye(dim,device=q.positions.device,dtype=q.positions.dtype)+.03).expand(len(q.positions),-1,-1).clone()
    values=(q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,e['queryVelocities'],e['referenceVelocities'],e['queryVelocities']*.7,e['referenceVelocities']*.7,ctx.domain.min,ctx.domain.max,e['queryEnergies'],e['referenceEnergies'],*ctx.corrections.volumes,qc.A,qc.B,qc.gradA,qc.gradB,L,q.positions.new_full((dim,),-.5))
    v=tuple(x.detach().clone().requires_grad_() for x in values)
    def states(values):
        q=replace(ctx.query,positions=values[0],supports=values[2],masses=values[4],densities=values[6]);r=q if alias else replace(ctx.reference,positions=values[1],supports=values[3],masses=values[5],densities=values[7])
        return q,r,replace(ctx.domain,min=values[12],max=values[13])
    def run(values,backend='native',adjacency='fixture',properties=None,selected=None,rho0=1.3,c0=2.1):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        c=replace(qc,A=values[18],B=values[19],gradA=values[20],gradB=values[21]) if correction in ('crk','all') else None
        volume=correction in ('volume','all');renorm=values[22] if correction in ('renorm','all') else None
        kwargs=dict(queryGradRho=values[8],referenceGradRho=values[8] if alias else values[9],queryGradRhoL=values[10],referenceGradRhoL=values[10] if alias else values[11],
            queryVolumes=values[16] if volume else None,referenceVolumes=(values[16] if alias else values[17]) if volume else None,crkState=c,renormalizationState=renorm,
            queryField=values[14] if use_field else None,referenceField=(values[14] if alias else values[15]) if use_field else None,gravity=values[23],rho0=rho0,c0=c0)
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeDensityDiffusionDeltaSPH(q,ctx.properties if properties is None else properties,d,scheme if selected is None else selected,adjacency=a,referenceParticles=r,**kwargs)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    run.roundoff=(ctx,alias,correction,use_field,scheme)
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


class DeclaredGradient(torch.autograd.Function):
    """Independent Wendland value with Warp's declared regularized Jacobian.

    The registered gradient Hessian is an explicit operator contract, rather
    than the derivative of the normalization used by its primal expression.
    """
    @staticmethod
    def forward(ctx,dx,H,D,epsilon):
        ctx.save_for_backward(dx,H);ctx.dim=D;ctx.epsilon=epsilon
        r=dx.norm(dim=-1);q=r/H;power=3 if D==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[D-1]
        first=-power*(power+1)*q*(1-q).clamp_min(0)**(power-1)
        return (C*first/H**(D+1))[...,None]*dx/r.clamp_min(epsilon)[...,None]
    @staticmethod
    def backward(ctx,bar):
        dx,H=ctx.saved_tensors;D=ctx.dim;epsilon=ctx.epsilon;r=dx.norm(dim=-1);q=r/H;power=3 if D==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[D-1]
        first=-power*(power+1)*q*(1-q).clamp_min(0)**(power-1)
        second=-12*(3*q*q-4*q+1) if D==1 else 20*(4*q-1)*(1-q).clamp_min(0)**2
        supported=q<=1;first=torch.where(supported,first,0);second=torch.where(supported,second,0)
        outer=dx[..., :,None]*dx[...,None,:];eye=torch.eye(D,device=dx.device,dtype=dx.dtype)
        A=outer/(r*r+epsilon**2*H*H)[...,None,None]
        A=torch.where(((q<epsilon)[...,None,None])&(eye.bool()),torch.ones_like(A),A)
        B=-outer/(r**3+epsilon**3*H**3)[...,None,None]+eye/(r+epsilon**2*H)[...,None,None]
        hessian=A*(C*second/H**(D+2))[...,None,None]+B*(C*first/H**(D+1))[...,None,None]
        support=(dx/r.clamp_min(epsilon)[...,None])*(-C*(q*second+(D+1)*first)/H**(D+2))[...,None]
        gx=torch.einsum('...cd,...c->...d',hessian,bar)
        gh=(support*bar).sum(-1).sum_to_size(H.shape)
        return gx,gh,None,None


def geometry(v,ctx,alias=False,correction='all'):
    D=ctx.domain.dim;x,y,h,jh,mi,m,rho,rrho,qG,rG,qGL,rGL,lo,hi,F,rF,qV,rV,A,B,GA,GB,L,gravity=v
    if alias:y=x;jh=h;m=mi;rrho=rho;rG=qG;rGL=qGL;rF=F;rV=qV
    dx=x[:,None]-y[None];length=hi-lo;dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);radius=dx.norm(dim=-1)
    mode=ctx.properties.supportMode
    H=h[:,None] if mode==sph.SupportScheme.Gather else jh[None] if mode==sph.SupportScheme.Scatter else .5*(h[:,None]+jh[None]) if mode==sph.SupportScheme.MeanSymmetric else torch.where(h[:,None]>jh[None],h[:,None],jh[None])
    C=(1.25,7/math.pi,21/(2*math.pi))[D-1];power=3 if D==1 else 4;eps=1e-7 if ctx.query.positions.dtype==torch.float32 else 1e-15
    def kernel(H):
        z=radius/H;t=(1-z).clamp_min(0);W=C*t**power*(1+power*z)/H**D;first=-power*(power+1)*z*t**(power-1)
        return W,DeclaredGradient.apply(dx,H,D,eps)
    if mode in (sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric):
        wi,gi=kernel(h[:,None]);wj,gj=kernel(jh[None]);W=.5*(wi+wj);g=.5*(gi+gj)
    else:W,g=kernel(H)
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        norm=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),D);W=W*norm;g=g*norm
    if correction in ('crk','all'):
        polynomial=1+(B[:,None]*dx).sum(-1);Aw=A[:,None]*W
        g=Aw[...,None]*B[:,None]+(A[:,None]*polynomial)[...,None]*g+(polynomial*W)[...,None]*GA[:,None]+Aw[...,None]*torch.einsum('ncd,njd->njc',GB,dx)
    if correction in ('renorm','all'):g=torch.einsum('ncd,njd->njc',L,g)
    volume=rV[None] if correction in ('volume','all') else m[None]/rrho[None]
    return dx,radius,g,volume,rho,rrho


def equation(v,ctx,alias=False,correction='all',use_field=False,scheme=DensityDiffusionScheme.deltaSPH,rho0=1.3,c0=2.1):
    dx,radius,g,volume,rho,rrho=geometry(v,ctx,alias,correction)
    h=v[2];qG=v[8];rG=v[8] if alias else v[9];qGL=v[10];rGL=v[10] if alias else v[11];F=v[14];rF=v[14] if alias else v[15];gravity=v[23];x=v[0];y=x if alias else v[1]
    fi=F[:,None] if use_field else rho[:,None];fj=rF[None] if use_field else rrho[None];s=scheme.value
    if s in (0,3,5):grad=qGL[:,None]+rGL[None]
    elif s in (1,4):grad=qG[:,None]+rG[None]
    else:grad=torch.zeros_like(dx)
    epsilon=radius+1e-14*h[:,None]
    if s in (3,4):psi=-grad
    elif s==6:psi=-2*rho0*((fj-fi)/fi)[...,None]*dx/(radius**2+.01*h[:,None]**2)[...,None]
    else:
        difference=fj-fi
        if s==7:difference=difference+rho0*(gravity*dx).sum(-1)/c0**2
        pair=2*difference[...,None]*(dx/epsilon[...,None])/epsilon[...,None]
        psi=-grad-pair if s in (0,1) else grad-pair if s==5 else -pair
    topology=torch.zeros_like(radius,dtype=torch.bool)
    for i in range(len(x)):
        begin=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);topology[i,ctx.adjacency.paddedJ[begin:begin+count].long()]=True
    # Unique smooth CSR only; duplicate traversal has separate Warp controls.
    return torch.where(topology,volume*(psi*g).sum(-1),0).sum(1)


def compare(v,run,independent=None,categories=False,**kwargs):
    config=getattr(run,'roundoff',None)
    bounded=(config is not None and v[0].dtype==torch.float32 and v[0].shape[1]==1 and config[0].properties.kernel.value in (0,20)
        and not config[0].properties.calibrateNormalization and not config[0].query.kinds.count_nonzero() and not config[0].reference.kinds.count_nonzero() and not categories)
    geometry=(0,1,12,13)
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b);seed=torch.linspace(-.2,.8,len(a),device=a.device,dtype=a.dtype) if weighted else torch.ones_like(a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        for k,(x,y) in enumerate(zip(ga,gb)):
            if not (bounded and k in geometry):close(x,y)
            if categories:assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
        if not categories:assert all(torch.isfinite(x).all() for x in (*ga,*gb,a,b))
        oracle=()
        if independent is not None:
            # Evaluate the independent declared equation in double precision.
            oracle_inputs=tuple(x.detach().double().requires_grad_() for x in v) if v[0].dtype==torch.float32 else v
            z=independent(oracle_inputs);close(a,z.to(a.dtype));gz=bars(z,oracle_inputs,seed.to(z.dtype));oracle=(gz,)
            for k,(x,y) in enumerate(zip(ga,gz)):
                if not (bounded and k in geometry):close(x,y.to(x.dtype))
        if bounded:
            from _delta_density_roundoff import assert_products
            assert_products(v,*config[:1],seed,*config[1:],ga,gb,*oracle)
        direction=tuple(torch.nan_to_num(x.detach()).cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kwargs)).tangent
        close((tangent*seed).sum(),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_forward_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,independent=lambda x:equation(x,ctx,alias))


@pytest.mark.parametrize('scheme',list(DensityDiffusionScheme))
@pytest.mark.parametrize('correction',['raw','volume','crk','renorm','all'])
def test_all_flux_schemes_and_corrections(scheme,correction):
    dim=1+scheme.value%3;field=bool(scheme.value%2);ctx,v,states,run=case(dim,correction=correction,use_field=field,scheme=scheme)
    compare(v,run,independent=lambda x:equation(x,ctx,correction=correction,use_field=field,scheme=scheme))


@pytest.mark.parametrize('scheme',list(DensityDiffusionScheme))
def test_actual_reverse_forward_gradcheck(scheme):
    ctx,v,states,run=case(1+scheme.value%3,use_field=bool(scheme.value%2),scheme=scheme)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)
@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_metadata(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run);old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[2])) for _ in range(3)]
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_fixed_prebuilt_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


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
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[8].mul_(1.02);v[10].add_(.03)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)




@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('correction',['raw','all'])
def test_all_kernel_corrected_products(kernel,correction):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3,correction=correction);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_policies_independent_equation(dim,support):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx))


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_normalization(direction,calibration):
    ctx,v,states,run=case(2);ctx.query.kinds[::2]=1;ctx.reference.kinds[::3]=1
    props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3,positiveDivergence=True)
    compare(v,run,properties=props)


def branch_case(branch,scheme=DensityDiffusionScheme.densityOnly,correction='raw',use_field=False):
    ctx,v,states,run=case(1,scheme=scheme,correction=correction,use_field=use_field);ctx.domain.periodic.zero_();a=ctx.adjacency
    with torch.no_grad():
        v[0].fill_(.5);v[1].fill_(.25);v[2].fill_(1);v[3].fill_(1);v[6].fill_(1);v[7].fill_(2);v[8].fill_(.2);v[9].fill_(.3);v[10].fill_(.2);v[11].fill_(.3);v[14].fill_(1);v[15].fill_(2)
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        if branch=='self':a.paddedJ[0]=0
        if branch=='empty':a.numNeighbors.zero_()
        if branch=='masked':ctx.query.kinds[0]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='reference_masked':ctx.reference.kinds[1]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='coincident':v[1][1]=.5
        if branch=='cutoff':v[1][1]=1.5
        if branch=='outside':v[1][1]=2.
        if branch=='inside':v[1][1]=torch.nextafter(v[0].new_tensor(1.5),v[0].new_tensor(.5))
        if branch=='zero_flux':v[7].fill_(1);v[15].fill_(1)
        if branch=='zero_volume':v[17].zero_();v[7].zero_()
    return ctx,v,states,run


@pytest.mark.parametrize('branch',['self','empty','masked','reference_masked','coincident','cutoff','outside','inside','zero_flux','zero_volume'])
def test_branches_and_zero_factor_derivatives(branch):
    correction='volume' if branch=='zero_volume' else 'raw';field=branch=='zero_volume';ctx,v,states,run=branch_case(branch,correction=correction,use_field=field);compare(v,run)
    y=run(v);g=bars(y,v,torch.ones_like(y))
    if branch in ('empty','masked','reference_masked','coincident','cutoff','outside','zero_flux','zero_volume'):assert not y.count_nonzero()
    if branch=='zero_volume':assert g[17].count_nonzero() and not g[7].count_nonzero()
    if branch=='zero_flux':assert g[6].count_nonzero()
    if branch=='self':assert y[0]!=0  # No entropy-like self continue belongs here.


def test_coincident_nonzero_flux_observes_custom_gradient_hessian():
    ctx,v,states,run=branch_case('coincident',scheme=DensityDiffusionScheme.deltaOnly);compare(v,run)
    y=run(v);g=bars(y,v,torch.ones_like(y));assert not y.count_nonzero() and g[0].count_nonzero() and g[1].count_nonzero()


def test_zero_seed_unused_roles_and_float_version_guard():
    ctx,v,states,run=case(use_field=True);y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    g=bars(run(v),v,torch.ones_like(y))
    for k in (4,5,6,7,8,9,16,23):assert not g[k].count_nonzero()
    y=run(v)
    with torch.no_grad():v[18].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_actual_alias_reverse_forward_gradcheck(dim):
    ctx,v,states,run=case(dim,alias=True,use_field=True)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('scheme',[DensityDiffusionScheme.deltaSPH,DensityDiffusionScheme.fourtakas2019])
def test_public_gradient_scalar_and_scaled_density_composition(dim,scheme,monkeypatch):
    from warpSPH.modules.density.gradRhoL import computeGradRhoL
    from warpSPH.modules.deltaSPH.densityDiffusion import computeScalarFieldDiffusion,computeDensityDiffusion
    ctx,v,states,run=case(dim,alias=True)
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain,dim=dim)
    config=SimpleNamespace(diffusionParams=SimpleNamespace(densityDelta=.07,densityDiffusionTerm=scheme),fluid=SimpleNamespace(fixedSoundSpeed=2.1,restDensity=1.3),gravityConfig=SimpleNamespace(active=True,direction=v[23],magnitude=.5))
    def evaluate(values,backend='native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);q,r,d=states(values);cfg.domain=d;config.gravityConfig.direction=values[23]
        gf=computeGradRhoL(q,cfg,None,ctx.adjacency,values[22],field=values[14]);gr=computeGradRhoL(q,cfg,None,ctx.adjacency,values[22])
        raw=computeScalarFieldDiffusion(q,cfg,ctx.adjacency,scheme,gradField=gf,gradFieldL=gf,field=values[14],rho0=1.3,c0=2.1,gravity=values[23])
        scaled=computeDensityDiffusion(q,cfg,config,ctx.adjacency,gr,gr)
        return raw,scaled
    a=evaluate(v);b=evaluate(v,'warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(x.detach().cos()*.1 for x in a);ga=bars(a,v,seed);gb=bars(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():
        tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in evaluate(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))))
    close(sum((s*t).sum() for s,t in zip(seed,tangent)),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('scenario',[
    (sph.KernelFunctions.Wendland2,0.,'raw'),(sph.KernelFunctions.Wendland2,0.,'all'),
    (sph.KernelFunctions.CubicSpline,1e-16,'raw'),(sph.KernelFunctions.CubicSpline,1e-16,'all'),
    (sph.KernelFunctions.ViscosityKernel,0.,'raw'),(sph.KernelFunctions.ViscosityKernel,0.,'all'),
    (sph.KernelFunctions.AdhesionKernel,1.,'raw'),(sph.KernelFunctions.AdhesionKernel,1.,'all'),
    (sph.KernelFunctions.ViscosityKernel,1.2,'raw'),(sph.KernelFunctions.ViscosityKernel,1.2,'all')])
def test_kernel_boundary_reverse_categories(scenario):
    kernel,separation,correction=scenario;ctx,v,states,run=branch_case('active',scheme=DensityDiffusionScheme.deltaOnly,correction=correction)
    ctx.properties=replace(ctx.properties,kernel=kernel)
    with torch.no_grad():v[0].zero_();v[1].fill_(separation)
    a=run(v);b=run(v,backend='warp');close(a,b)
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v),v,seed);gb=bars(run(v,backend='warp'),v,seed)
        for x,y in zip(ga,gb):
            close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
    if kernel not in (sph.KernelFunctions.ViscosityKernel,sph.KernelFunctions.AdhesionKernel):compare(v,run)


@pytest.mark.parametrize('branch',['zero_field_denominator','zero_density','outside_infinite_volume'])
def test_physical_singular_reverse_categories(branch):
    scheme=DensityDiffusionScheme.moltenicolagrossi2009 if branch=='zero_field_denominator' else DensityDiffusionScheme.deltaOnly
    ctx,v,states,run=branch_case('outside' if branch=='outside_infinite_volume' else 'active',scheme=scheme,use_field=True)
    with torch.no_grad():
        if branch=='zero_field_denominator':v[14].zero_()
        else:v[7].zero_()
    a=run(v);b=run(v,backend='warp');close(a,b)
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v),v,seed);gb=bars(run(v,backend='warp'),v,seed)
        for x,y in zip(ga,gb):
            close(x,y);assert torch.equal(x.isnan(),y.isnan()) and torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))


def test_empty_populations_have_zero_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeDensityDiffusionDeltaSPH(q,ctx.properties,d,DensityDiffusionScheme.densityOnly,adjacency=adj,referenceParticles=r)
    assert y.shape==(0,);assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


@pytest.mark.parametrize('distance',[3e-5,1e-4])
def test_small_distance_wendland_flux_uses_explicit_polynomial(distance):
    ctx,v,states,run=branch_case('active')
    with torch.no_grad():v[0].zero_();v[1].fill_(distance)
    actual=run(v);control=run(v,backend='warp');close(actual,control)
    # Eliminating the common radius analytically gives this finite density-only
    # flux. A radial product-rule subtraction loses FP32 digits here.
    r=(v[0][0,0].detach().double()-v[1][1,0].detach().double()).abs();h=v[2][0].detach().double()
    expected=30*(v[5][1].detach().double()/v[7][1].detach().double())*(v[7][1].detach().double()-v[6][0].detach().double())*(r/(r+1e-14*h))**2*(1-r/h)**2/h**3
    close(actual[0],expected.to(actual.dtype))
