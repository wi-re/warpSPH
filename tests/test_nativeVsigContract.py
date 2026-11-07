"""Signal-speed strict first-winner products; no AD through topology/argmax."""
from dataclasses import replace
from types import SimpleNamespace
import os
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from _liu_contract import close
from warpSPH.modules.shockCapturing.wp_vsig import computeVsigWarp


def case(dim=2,sound=True,alias=False,maximum=False):
    ctx,e=fixture(dim,sph.get_torch_precision(),equal=alias);q,r=ctx.query,ctx.reference
    v=tuple(x.detach().clone().requires_grad_() for x in (q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,e['queryVelocities'],e['referenceVelocities'],e['queryCs'],e['referenceCs'],ctx.domain.min,ctx.domain.max))
    def states(values):
        q=replace(ctx.query,positions=values[0],supports=values[2],masses=values[4],densities=values[6]);r=q if alias else replace(ctx.reference,positions=values[1],supports=values[3],masses=values[5],densities=values[7])
        return q,r,replace(ctx.domain,min=values[12],max=values[13])
    def run(values,backend='native',adjacency='fixture',properties=None):
        q,r,domain=states(values);a=ctx.adjacency if isinstance(adjacency,str) else adjacency
        if backend=='warp' and isinstance(a,sph.AdjacencyList):a=replace(a,paddedJ=a.paddedJ.to(sph.get_torch_index_dtype()),edgeOffsets=a.edgeOffsets.to(sph.get_torch_offset_dtype()))
        old=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        from warpSPH.modules.shockCapturing.ReadHayfield2012.kernels import computeReadHayfieldVmaxWarp
        operation=computeReadHayfieldVmaxWarp if maximum else computeVsigWarp
        try:return operation(q,ctx.properties if properties is None else properties,domain,adjacency=a,referenceParticles=r,queryVelocities=values[8],referenceVelocities=values[8] if alias else values[9],queryCs=values[10] if sound else None,referenceCs=(values[10] if alias else values[11]) if sound else None)
        finally:
            if old is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=old
    return ctx,v,states,run


def equation(v,ctx,sound=True,maximum=False):
    x,y,h,g,_,_,_,_,u,w,ci,cj,lo,hi=v;result=[];length=hi-lo
    for i in range(len(x)):
        best=ci[i] if maximum else x.reshape(-1)[:0].sum();value=0.;found=False
        start=int(ctx.adjacency.edgeOffsets[i]);count=int(ctx.adjacency.numNeighbors[i])
        for j in ctx.adjacency.paddedJ[start:start+count].tolist():
            dx=x[i]-y[j];dx=torch.where(ctx.domain.periodic,dx-torch.floor(dx/length+.5).detach()*length,dx);r=dx.norm()
            mode=ctx.properties.supportMode
            support=h[i] if mode==sph.SupportScheme.Gather else g[j] if mode==sph.SupportScheme.Scatter else .5*(h[i]+g[j]) if mode==sph.SupportScheme.MeanSymmetric else torch.maximum(h[i],g[j])
            if i!=j and bool(r>=support):continue
            mu=((u[i]-w[j])*dx).sum()/(r+1e-14*h[i]);z=ci[i]+cj[j]-3*mu if maximum else torch.where(mu>0,torch.zeros_like(mu),(.5*(ci[i]+cj[j]) if sound else 1)-mu)
            if (maximum and not found) or bool(z.detach()>value):best=z;value=float(z.detach());found=True
        result.append(best)
    return torch.stack(result)


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def compare(v,run,independent=None,categories=False,roundoff=None,**kwargs):
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b)
        seed=torch.linspace(.2,.8,len(a),device=a.device,dtype=a.dtype) if weighted else torch.ones_like(a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        if roundoff is None:
            for x,y in zip(ga,gb):close(x,y)
        else:roundoff(seed,ga,gb)
        assert all(torch.isfinite(x).all() for x in (a,b))
        if categories:
            for x,y in zip(ga,gb):
                assert torch.equal(torch.isnan(x),torch.isnan(y))
                assert torch.equal(torch.isposinf(x),torch.isposinf(y))
                assert torch.equal(torch.isneginf(x),torch.isneginf(y))
        else:assert all(torch.isfinite(x).all() for x in (*ga,*gb))
        duality=ga
        if independent is not None:
            z=independent(v);close(a,z)
            independent_bars=bars(z,v,seed)
            for x,y in zip(ga,independent_bars):
                if categories:close(x[torch.isfinite(x)],y[torch.isfinite(x)])
                else:close(x,y)
            if categories:duality=independent_bars
        direction=tuple(torch.nan_to_num(x.detach()).cos()*(k+1)*.001 for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():
            tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kwargs)).tangent
        close((tangent*seed).sum(),sum((g*t).sum() for g,t in zip(duality,direction)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('sound',[False,True])
@pytest.mark.parametrize('alias',[False,True])
def test_public_scalar_weighted_reverse_jvp_and_aliases(dim,sound,alias):
    ctx,v,states,run=case(dim,sound,alias)
    arithmetic=None
    if alias and dim==1 and v[0].dtype==torch.float32:
        from _vsig_roundoff import assert_alias_roundoff
        arithmetic=lambda seed,*products:assert_alias_roundoff(v,ctx,seed,sound,*products)
    compare(v,run,independent=None if alias else lambda x:equation(x,ctx,sound),roundoff=arithmetic)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('dim',[1,2,3])
def test_support_and_independent_equation(support,dim):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_kernel_parameter_does_not_change_signal_formula(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('sound',[False,True])
def test_actual_reverse_forward_gradcheck(dim,sound):
    ctx,v,states,run=case(dim,sound)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('branch',['tie','zero','receding','nan_loser','outside_infinite','self_outside','cutoff','inside','coincident','near','empty'])
def test_winner_ties_guards_and_zero_seed(branch):
    ctx,v,states,run=case(1);ctx.domain.periodic.zero_();adj=ctx.adjacency
    with torch.no_grad():
        v[0].fill_(.5);v[1].fill_(.25);v[1][2]=.75;v[2].fill_(1);v[3].fill_(1);v[8].zero_();v[9].zero_();v[10].fill_(2);v[11].fill_(3)
        adj.numNeighbors.zero_();adj.numNeighbors[0]=2;adj.paddedJ[:2]=adj.paddedJ.new_tensor([1,2])
        if branch=='zero':v[10].zero_();v[11].zero_()
        if branch=='receding':v[9][1]=-1;v[9][2]=1
        if branch=='nan_loser':v[9][1]=float('nan')
        if branch=='outside_infinite':v[1][1]=float('inf')
        if branch=='self_outside':adj.numNeighbors[0]=1;adj.paddedJ[0]=0;v[1][0]=2.
        if branch in ('cutoff','inside'):
            adj.numNeighbors[0]=1;v[1][1]=1.5 if branch=='cutoff' else torch.nextafter(v[0].new_tensor(1.5),v[0].new_tensor(.5))
        if branch in ('coincident','near'):
            adj.numNeighbors[0]=1;v[0].zero_();v[1][1]=0. if branch=='coincident' else 1e-16;v[8].fill_(1)
        if branch=='empty':adj.numNeighbors.zero_()
    pathological=branch=='nan_loser'
    compare(v,run,independent=lambda x:equation(x,ctx),categories=pathological)
    y=run(v);seed=torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype)
    zero=bars(y,v,seed)
    if pathological:
        expected=bars(run(v,backend='warp'),v,seed)
        for x,z in zip(zero,expected):close(x,z)
        assert any(torch.isnan(x).any() for x in zero)
    else:assert all(not x.count_nonzero() for x in zero)
    if branch=='tie':
        y=run(v);seed=torch.zeros_like(y);seed[0]=1;g=bars(y,v,seed)
        close(g[11][1],y.new_tensor(.5));assert not g[11][2].count_nonzero()


@pytest.mark.parametrize('direction',[sph.OperationDirection.FluidToFluid,sph.OperationDirection.BoundaryToFluid,sph.OperationDirection.TrueAllToToAll])
def test_kind_masks_and_ignored_nonfinite_fields(direction):
    ctx,v,states,run=case();ctx.query.kinds[::3]=1;ctx.reference.kinds[::4]=1
    with torch.no_grad():
        for k in (4,5,6,7):v[k].fill_(float('nan'))
    compare(v,run,properties=replace(ctx.properties,operationMode=direction))


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_metadata_guards(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,independent=lambda x:equation(x,ctx))
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);values=[bars(run(v),v,torch.ones_like(v[2])) for _ in range(3)]
        for x,y in zip(values[0],values[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)
    y=run(v)
    with torch.no_grad():v[8].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_prebuilt_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim)
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        # Freeze construction too: retaining a default-stream constructor graph
        # pins leaf accumulators even when the borrowed arrays are detached.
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


@pytest.mark.parametrize('dim',[1,2,3])
def test_public_cullen_terms_reverse_and_jvp_composition(dim,monkeypatch):
    from warpSPH.modules.shockCapturing.CullenDehnen2010.switch import computeCullenTerms
    from warpSPH.configurations.moduleConfigurations.viscositySwitchParameters import ViscositySwitchConfig
    ctx,v,states,run=case(dim,alias=True)
    v=(*v,torch.full_like(v[2],.3).requires_grad_(),torch.full_like(v[2],.1).requires_grad_())
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain,supportMode=ctx.properties.supportMode)
    scheme=SimpleNamespace(viscositySwitchParams=ViscositySwitchConfig())
    def evaluate(values,backend='native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);q,r,d=states(values);cfg.domain=d
        q.velocities=values[8];q.soundspeeds=values[10];q.divergence=values[14];q.alpha0s=values[15]
        alpha,s=computeCullenTerms(.01,q,cfg,scheme,adjacency=ctx.adjacency)
        return alpha,s.alphas,s.v_sig,s.R,s.Xi,s.div
    a=evaluate(v);b=evaluate(v,'warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(x.detach().cos()*.1 for x in a);ga=bars(a,v,seed);gb=bars(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():
        tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in evaluate(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))))
    close(sum((s*t).sum() for s,t in zip(seed,tangent)),sum((g*t).sum() for g,t in zip(ga,direction)))



def test_nan_loser_reference_zero_adjoint_replay():
    test_winner_ties_guards_and_zero_seed('nan_loser')
    test_winner_ties_guards_and_zero_seed('outside_infinite')


def test_state_field_fallback_and_unused_correction_zeros(monkeypatch):
    ctx,v,states,run=case(alias=True);q,r,d=states(v);q.velocities=v[8];q.soundspeeds=v[10]
    A=ctx.corrections.crk[0].A.detach().requires_grad_();volume=ctx.corrections.volumes[0].detach().requires_grad_();crk=replace(ctx.corrections.crk[0],A=A)
    inputs=(*v,A,volume);out=[];grad=[]
    for backend in ('native','warp'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=computeVsigWarp(q,ctx.properties,d,adjacency=ctx.adjacency,crkState=crk,queryVolumes=volume,referenceVolumes=volume)
        out.append(y);grad.append(bars(y,inputs,torch.ones_like(y)))
    close(*out)
    for x,y in zip(*grad):close(x,y)
    assert not grad[0][-1].count_nonzero() and not grad[0][-2].count_nonzero()
    # Supplying reference sound alone keeps the reference's default-unit policy.
    q.soundspeeds=None;ignored=torch.full_like(v[11],float('nan')).requires_grad_()
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    y=computeVsigWarp(q,ctx.properties,d,adjacency=ctx.adjacency,referenceCs=ignored)
    g,=torch.autograd.grad(y.sum(),ignored);assert not g.count_nonzero()


def test_empty_populations_have_zero_products():
    ctx,v,states,run=case();q,r,d=states(v)
    def empty(st):return replace(st,positions=st.positions[:0],supports=st.supports[:0],masses=st.masses[:0],densities=st.densities[:0],kinds=st.kinds[:0])
    q,r=empty(q),empty(r);adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
    y=computeVsigWarp(q,ctx.properties,d,adjacency=adj,referenceParticles=r,queryVelocities=v[8][:0],referenceVelocities=v[9][:0],queryCs=v[10][:0],referenceCs=v[11][:0])
    assert y.shape==(0,);assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))
