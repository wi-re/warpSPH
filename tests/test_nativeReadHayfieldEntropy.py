"""Read-Hayfield entropy pair products, branch contracts and switch coupling."""
from dataclasses import replace
from types import SimpleNamespace
import os,math
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from _liu_contract import close
from warpSPH.modules.shockCapturing.ReadHayfield2012.kernels import computeReadHayfieldEntropyDissipationWarp


def case(dim=2,alias=False,kernel=None):
    ctx,e=fixture(dim,sph.get_torch_precision(),equal=alias);q,r=ctx.query,ctx.reference
    if kernel is not None:ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel))
    values=(q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,e['queryVelocities'],e['referenceVelocities'],e['queryCs'],e['referenceCs'],ctx.domain.min,ctx.domain.max,e['queryAlphas'],e['referenceAlphas'],e['queryPressures'],e['referencePressures'],e['queryEnergies'],e['referenceEnergies'])
    v=tuple(x.detach().clone().requires_grad_() for x in values)
    def states(values):
        q=replace(ctx.query,positions=values[0],supports=values[2],masses=values[4],densities=values[6]);r=q if alias else replace(ctx.reference,positions=values[1],supports=values[3],masses=values[5],densities=values[7])
        return q,r,replace(ctx.domain,min=values[12],max=values[13])
    def run(values,backend='native',adjacency='fixture',properties=None,gamma=1.4):
        q,r,d=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeReadHayfieldEntropyDissipationWarp(q,ctx.properties if properties is None else properties,d,gamma,adjacency=a,referenceParticles=r,
            queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],queryCs=values[10],referenceCs=values[10] if alias else values[11],
            queryAlphas=values[14],referenceAlphas=values[14] if alias else values[15],queryPressures=values[16],referencePressures=values[16] if alias else values[17],queryEntropies=values[18],referenceEntropies=values[18] if alias else values[19])
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return ctx,v,states,run


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def equation(v,ctx,gamma=1.4):
    D=ctx.domain.dim;x,y,h,jh,_,m,rho,rrho,u,w,c,rc,lo,hi,alpha,ra,P,rP,A,rA=v
    dx=x[:,None]-y[None];length=hi-lo;dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);r=dx.norm(dim=-1)
    topology=torch.zeros_like(r,dtype=torch.bool)
    for i in range(len(x)):
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i]);topology[i,ctx.adjacency.paddedJ[start:start+count].long()]=True
    # Smooth independent fixtures have no duplicate edges; duplicate controls
    # compare the actual Warp traversal separately.
    rows=torch.arange(len(x),device=x.device)[:,None];cols=torch.arange(len(y),device=y.device)[None]
    mode=ctx.properties.supportMode
    pairh=h[:,None] if mode==sph.SupportScheme.Gather else jh[None] if mode==sph.SupportScheme.Scatter else .5*(h[:,None]+jh[None]) if mode==sph.SupportScheme.MeanSymmetric else torch.where(h[:,None]>jh[None],h[:,None],jh[None])
    eligible=topology&(rows!=cols)&(r<pairh)&(r>0);radius=torch.where(eligible,r,torch.ones_like(r))
    signal=c[:,None]+rc[None]-3*((u[:,None]-w[None])*dx).sum(-1)/radius;eligible=eligible&(signal>0)
    C=(1.25,7/math.pi,21/(2*math.pi))[D-1];power=3 if D==1 else 4;epsilon=1e-7 if x.dtype==torch.float32 else 1e-15
    def gradient(H,delta=dx):
        z=radius/H;first=-power*(power+1)*z*(1-z).clamp_min(0)**(power-1)
        return torch.where((z<=1)[...,None],(C*first/H**(D+1))[...,None]*delta/radius.clamp_min(epsilon)[...,None],0)
    if mode in (sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric):g=.5*(gradient(h[:,None])+gradient(jh[None]))
    else:g=gradient(pairh)
    K=(g*dx).sum(-1)/radius;contrast=(P[:,None]-rP[None]).abs()/(P[:,None]+rP[None]+1e-14)
    denominator=torch.where(rho>1e-14,rho,torch.full_like(rho,1e-14));ratio=(rrho[None]/denominator[:,None])**(gamma-1)
    value=(m[None]/(.5*(rho[:,None]+rrho[None])))*(.5*(alpha[:,None]+ra[None]))*signal*contrast*(A[:,None]-rA[None]*ratio)*K
    return torch.where(eligible,value,torch.zeros_like(value)).sum(1)


def compare(v,run,independent=None,categories=False,**kwargs):
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b);seed=torch.linspace(-.2,.8,len(a),device=a.device,dtype=a.dtype) if weighted else torch.ones_like(a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        for x,y in zip(ga,gb):
            close(x,y)
            if categories:
                assert torch.equal(torch.isnan(x),torch.isnan(y));assert torch.equal(torch.isposinf(x),torch.isposinf(y));assert torch.equal(torch.isneginf(x),torch.isneginf(y))
        if not categories:assert all(torch.isfinite(x).all() for x in (*ga,*gb,a,b))
        if independent is not None:
            z=independent(v);close(a,z)
            for x,y in zip(ga,bars(z,v,seed)):close(x,y)
        direction=tuple(torch.nan_to_num(x.detach()).cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kwargs)).tangent
        close((tangent*seed).sum(),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);compare(v,run,independent=None if alias else lambda x:equation(x,ctx))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,states,run=case(dim,alias)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_public_products(kernel):
    k=list(sph.KernelFunctions).index(kernel);ctx,v,states,run=case(1+k%3,kernel=kernel);compare(v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_support_policies_independent_equation(dim,support):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx))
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



def branch_case(branch):
    ctx,v,states,run=case(1);ctx.domain.periodic.zero_();adj=ctx.adjacency
    with torch.no_grad():
        v[0].fill_(.5);v[1].fill_(.25);v[2].fill_(1);v[3].fill_(1);v[8].zero_();v[9].zero_();v[10].fill_(2);v[11].fill_(3)
        v[6].fill_(1);v[7].fill_(1);v[14].fill_(.4);v[15].fill_(.6);v[16].fill_(2);v[17].fill_(1);v[18].fill_(2);v[19].fill_(1)
        adj.numNeighbors.zero_();adj.numNeighbors[0]=1;adj.paddedJ[0]=1
        if branch=='self':adj.paddedJ[0]=0
        if branch=='empty':adj.numNeighbors.zero_()
        if branch=='masked':ctx.query.kinds[0]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='reference_masked':ctx.reference.kinds[1]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='coincident':v[1][1]=.5
        if branch=='cutoff':v[1][1]=1.5
        if branch=='outside':v[1][1]=2.
        if branch=='inside':v[1][1]=torch.nextafter(v[0].new_tensor(1.5),v[0].new_tensor(.5))
        if branch=='signal_zero':v[10].zero_();v[11].zero_()
        if branch=='signal_negative':v[10].fill_(-3);v[11].fill_(-2)
        if branch=='pressure_zero':v[16].fill_(1)
        if branch=='alpha_zero':v[14].fill_(-.6)
        if branch=='entropy_zero':v[18].fill_(1)
        if branch.startswith('density_'):
            v[6].fill_(.5e-14 if branch=='density_below' else 1e-14 if branch=='density_tie' else 2e-14);v[7].fill_(2e-14)
    return ctx,v,states,run


@pytest.mark.parametrize('branch',['self','empty','masked','reference_masked','coincident','cutoff','outside','inside','signal_zero','signal_negative','pressure_zero','alpha_zero','entropy_zero','density_below','density_tie','density_above'])
def test_early_continues_and_zero_factor_derivatives(branch):
    ctx,v,states,run=branch_case(branch);compare(v,run)
    y=run(v);g=bars(y,v,torch.ones_like(y))
    if branch in ('self','empty','masked','reference_masked','coincident','cutoff','outside','signal_zero','signal_negative'):
        assert not y.count_nonzero() and all(not x.count_nonzero() for x in g)
    if branch in ('pressure_zero','alpha_zero','entropy_zero'):
        assert not y.count_nonzero()
        slot={'pressure_zero':16,'alpha_zero':14,'entropy_zero':18}[branch]
        assert g[slot].count_nonzero()


def test_zero_cotangent_unused_mass_and_saved_versions():
    ctx,v,states,run=case();y=run(v)
    g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    assert not bars(run(v),v,torch.ones_like(y))[4].count_nonzero()
    y=run(v)
    with torch.no_grad():v[18].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_public_read_terms_reverse_and_jvp_composition(dim,monkeypatch):
    from warpSPH.modules.shockCapturing.ReadHayfield2012.switch import computeReadHayfieldTerms,computeReadHayfieldUpdate
    from warpSPH.configurations.moduleConfigurations.viscositySwitchParameters import ViscositySwitchConfig
    ctx,v,states,run=case(dim,alias=True);v=(*v,torch.full_like(v[2],.15).requires_grad_())
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain,supportMode=ctx.properties.supportMode)
    scheme=SimpleNamespace(viscositySwitchParams=ViscositySwitchConfig(),gamma=1.4)
    def evaluate(values,backend='native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);q,r,d=states(values);cfg.domain=d
        q.velocities=values[8];q.soundspeeds=values[10];q.pressures=values[16];q.entropies=values[18];q.alpha0s=values[20]
        alpha,s=computeReadHayfieldTerms(.01,q,cfg,scheme,adjacency=ctx.adjacency)
        updated,u=computeReadHayfieldUpdate(s,.01,torch.zeros_like(q.velocities),q,cfg,scheme,adjacency=ctx.adjacency)
        assert updated is alpha and u.dudt_diss is s.dudt_diss
        return alpha,s.alphas,s.v_sig,s.div,s.dudt_diss
    a=evaluate(v);b=evaluate(v,'warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(x.detach().cos()*.1 for x in a);ga=bars(a,v,seed);gb=bars(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():
        tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in evaluate(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))))
    close(sum((s*t).sum() for s,t in zip(seed,tangent)),sum((g*t).sum() for g,t in zip(ga,direction)))


@pytest.mark.parametrize('slot',[0,2,5,6,7,8,10,12,14,16,18,19])
def test_one_input_forward_products(slot):
    ctx,v,states,run=case(1);y=run(v);seed=torch.linspace(.1,.7,len(y),device=y.device,dtype=y.dtype);g=bars(y,v,seed)
    direction=v[slot].detach().cos()*.01
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[slot]=torch.autograd.forward_ad.make_dual(values[slot],direction)
        tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    close((tangent*seed).sum(),(g[slot]*direction).sum())


def test_state_field_fallback(monkeypatch):
    ctx,v,states,run=case(alias=True);q,r,d=states(v)
    q.velocities=v[8];q.soundspeeds=v[10];q.pressures=v[16];q.entropies=v[18]
    out=[];grad=[]
    for backend in ('native','warp'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=computeReadHayfieldEntropyDissipationWarp(q,ctx.properties,d,1.4,queryAlphas=v[14],adjacency=ctx.adjacency)
        out.append(y);grad.append(bars(y,v,torch.ones_like(y)))
    close(*out)
    for x,y in zip(*grad):close(x,y)


def test_empty_populations_have_zero_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeReadHayfieldEntropyDissipationWarp(q,ctx.properties,d,1.4,adjacency=adj,referenceParticles=r,queryVelocities=v[8][:0],referenceVelocities=v[9][:0],queryCs=v[10][:0],referenceCs=v[11][:0],queryAlphas=v[14][:0],referenceAlphas=v[15][:0],queryPressures=v[16][:0],referencePressures=v[17][:0],queryEntropies=v[18][:0],referenceEntropies=v[19][:0])
    assert y.shape==(0,);assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


@pytest.mark.parametrize('singular',['zero_reference_density','zero_density_gamma_two','nan_velocity','pressure_pole'])
def test_singular_reverse_categories_and_formal_entropy_direction(singular):
    ctx,v,states,run=branch_case('active');gamma=2. if singular=='zero_density_gamma_two' else 1.4
    with torch.no_grad():
        if singular in ('zero_reference_density','zero_density_gamma_two'):v[7][1]=0
        if singular=='nan_velocity':v[9][1]=float('nan')
        if singular=='pressure_pole':v[17][1]=-v[16][0]-1e-14
    a=run(v,gamma=gamma);b=run(v,backend='warp',gamma=gamma);close(a,b)
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v,gamma=gamma),v,seed);gb=bars(run(v,backend='warp',gamma=gamma),v,seed)
        for x,y in zip(ga,gb):
            close(x,y);assert torch.equal(x.isnan(),y.isnan());assert torch.equal(torch.isposinf(x),torch.isposinf(y));assert torch.equal(torch.isneginf(x),torch.isneginf(y))
    if singular in ('zero_reference_density','zero_density_gamma_two'):
        # The entropy-only forward map stays finite even where the density
        # pullback of a fractional power is singular.
        with torch.autograd.forward_ad.dual_level():
            values=list(v);values[18]=torch.autograd.forward_ad.make_dual(v[18],torch.ones_like(v[18]))
            tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values),gamma=gamma)).tangent
        assert tangent.isfinite().all();assert tangent[0]!=0


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('calibration',[False,True])
def test_kind_masks_and_calibrated_gradient(direction,calibration):
    ctx,v,states,run=case(2);ctx.query.kinds[::2]=1;ctx.reference.kinds[::3]=1
    props=replace(ctx.properties,operationMode=direction,calibrateNormalization=calibration,n_h=1.3)
    compare(v,run,properties=props)
