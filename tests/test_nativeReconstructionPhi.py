"""Mean pair-factor native first-order extension; Warp helper tape is a control.

The public Warp diagnostic is primal-only. Integer topology and policy choices
are frozen; supplied Jacobian/Balsara fields are differentiable leaves here.
"""
from dataclasses import replace
from types import SimpleNamespace
import os
import pytest,torch
import warpSPHCore as sph
from _liu_contract import close
from test_nativeCRKOperators import fixture
from warpSPH.modules.util.native.nt_util import mean_phi
from warpSPH.modules.reconstruction.diagnostics import _pairPhiKernel,computePairPhiMean
from warpSPH.configurations.moduleConfigurations.diffusionParameters import DiffusionParameters


def case(dim=2,policy=3,limiter=0):
    ctx,e=fixture(dim,sph.get_torch_precision(),equal=True);q=ctx.query
    eye=torch.eye(dim,device=q.positions.device,dtype=q.positions.dtype)
    jac=eye[None]*(.6+torch.arange(7,device=eye.device,dtype=eye.dtype)[:,None,None]*.23)+e['queryVelocityTensor']*.04
    v=tuple(x.detach().requires_grad_() for x in (q.positions,q.supports,jac,q.supports*.15,ctx.domain.min,ctx.domain.max,e['queryVelocities'],q.masses,q.densities))
    p=DiffusionParameters();p.velocityPairPolicy=policy;p.limiterType=limiter;p.reconstructionEtaCrit=.4;p.reconstructionEtaFold=.18;p.reconstructionBalsaraPower=1.7
    def state(values):
        x,h,j,b,lo,hi,vel,m,rho=values
        st=replace(q,positions=x,supports=h,masses=m,densities=rho);st.velocities=vel
        return st,SimpleNamespace(kernel=ctx.properties.kernel,domain=replace(ctx.domain,min=lo,max=hi))
    def run(values,adjacency=None):
        st,cfg=state(values);return mean_phi(st,cfg,p,ctx.adjacency if adjacency is None else adjacency,values[2],values[3])
    return ctx,p,v,state,run


def pairs(adj):
    # Explicit live CSR traversal also supports holes, empty rows and duplicates.
    rows=[];cols=[]
    for i in range(len(adj.numNeighbors)):
        start=int(adj.edgeOffsets[i]);n=int(adj.numNeighbors[i]);rows.extend([i]*n);cols.extend(adj.paddedJ[start:start+n].tolist())
    return torch.tensor(rows,device=adj.paddedJ.device,dtype=sph.get_torch_index_dtype()),torch.tensor(cols,device=adj.paddedJ.device,dtype=sph.get_torch_index_dtype())


def reduce(phi,I,J,n):
    rows=I.long();mask=(I!=J).to(phi.dtype);counts=torch.bincount(rows,minlength=n)
    return torch.segment_reduce(phi*mask,'sum',lengths=counts)/torch.segment_reduce(mask,'sum',lengths=counts).clamp_min(1)


def taped(values,ctx,p):
    from warpSPHCore.autograd import warpWrapper,launch_kernel
    I,J=pairs(ctx.adjacency);dim=ctx.domain.dim
    def launch(x,h,j,b,lo,hi,vel,m,rho,ii,jj,periodic):
        d=sph.domainData();d.domainMin=lo;d.domainMax=hi;d.periodicity=periodic;d.dim=dim
        return launch_kernel(_pairPhiKernel,len(I),sph.scalar_t,ii,jj,x,vel,h,j,b,d,int(p.velocityPairPolicy),ctx.properties.kernel.value,sph.scalar_t(p.reconstructionEtaCrit),sph.scalar_t(p.reconstructionEtaFold),sph.scalar_t(p.reconstructionBalsaraPower),int(p.limiterType))
    phi=warpWrapper(launch,*values,I,J,ctx.domain.periodic)
    return reduce(phi,I,J,len(values[0]))


def equation(values,ctx,p):
    x,h,j,b,lo,hi,*_=values;I,J=pairs(ctx.adjacency);ii=I.long();jj=J.long()
    dx=x[ii]-x[jj];length=hi-lo;dx=dx-torch.floor(dx/length+.5).detach()*length
    def mn(a,b):return torch.where(a<b,a,b)
    def cap(a):return torch.where(a<1,a,torch.ones_like(a))
    if p.velocityPairPolicy==1:phi=h[ii]*0+1
    else:
        half=dx*.5;gi=torch.einsum('ni,nij,nj->n',half,j[ii],half);gj=torch.einsum('ni,nij,nj->n',half,j[jj],half)
        ri=torch.where(gj.abs()>1e-30,gi/torch.where(gj.abs()>1e-30,gj,torch.ones_like(gj)),torch.ones_like(gi))
        rj=torch.where(gi.abs()>1e-30,gj/torch.where(gi.abs()>1e-30,gi,torch.ones_like(gi)),torch.ones_like(gi))
        z=mn(ri,rj);safe=torch.where(z>0,z,torch.ones_like(z));r=mn(safe,1/safe)
        options=[safe*(2/(1+safe))**2,r,2*r/(1+r),r*(1+r)/(1+r*r),mn(2*r,.5*(1+r)),cap(2*r),1.5*r*(1+r)/(1+r+r*r)]
        phi=torch.where(z>0,cap(options[p.limiterType]),torch.zeros_like(z))
        # Exclude self before the norm so zero-distance self tangents stay finite.
        safe_dx=torch.where((I!=J)[:,None],dx,torch.ones_like(dx))
        eta=mn((safe_dx/h[ii,None]).norm(dim=1),(safe_dx/h[jj,None]).norm(dim=1))
        phi=phi*torch.where(eta<p.reconstructionEtaCrit,torch.exp(-((eta-p.reconstructionEtaCrit)/p.reconstructionEtaFold)**2),torch.ones_like(eta))
        phi=torch.where(phi>0,cap(phi),torch.zeros_like(phi))
    if p.velocityPairPolicy==3:
        avg=(b[ii]+b[jj])*.5;phi=phi*torch.where(avg>0,1-torch.where(avg>0,avg,torch.ones_like(avg))**p.reconstructionBalsaraPower,torch.ones_like(avg))
    return reduce(phi,I,J,len(x))


def bars(y,v,seed):return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(y,v,seed,allow_unused=True)))


def compare(ctx,p,v,run,independent=True):
    for weighted in (False,True):
        a=run(v);b=taped(v,ctx,p);close(a,b)
        seed=a.detach().cos() if weighted else torch.ones_like(a)
        ga=bars(a,v,seed);gb=bars(b,v,seed)
        assert all(torch.isfinite(g).all() for g in (*ga,*gb))
        for x,y in zip(ga,gb):close(x,y)
        if independent:
            c=equation(v,ctx,p);close(a,c)
            for x,y in zip(ga,bars(c,v,seed)):close(x,y)
        directions=tuple(x.detach().cos()*.013 for x in v)
        with torch.autograd.forward_ad.dual_level():
            tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)))).tangent
        close((seed*tangent).sum(),sum((x*t).sum() for x,t in zip(ga,directions)))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('policy',[1,2,3,4])
@pytest.mark.parametrize('limiter',range(7))
def test_policies_limiters_scalar_weighted_reverse_and_jvp(dim,policy,limiter):
    ctx,p,v,state,run=case(dim,policy,limiter);compare(ctx,p,v,run)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('limiter',[0,2])
def test_actual_reverse_forward_gradcheck(dim,limiter):
    ctx,p,v,state,run=case(dim,3,limiter)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('branch',['zero','tiny','opposed','tie','bzero','coincident','threshold','outside'])
@pytest.mark.parametrize('limiter',[0,1,5])
def test_branch_guards_and_ties(branch,limiter):
    ctx,p,v,state,run=case(1,3,limiter)
    with torch.no_grad():
        if branch=='zero':v[2].zero_()
        if branch=='tiny':v[2].fill_(1e-32)
        if branch=='opposed':v[2][::2].neg_()
        if branch=='tie':v[2].fill_(1);v[1].fill_(1)
        if branch=='bzero':v[3].zero_();p.reconstructionBalsaraPower=.5
        if branch=='coincident':v[0].fill_(.2)
        if branch=='threshold':v[0].fill_(.2);v[0][1:]=.4;v[1].fill_(.5);p.reconstructionEtaCrit=.4
        if branch=='outside':v[1].fill_(.01);ctx.query.kinds[::2]=1
    compare(ctx,p,v,run,independent=False)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_determinism_and_topology(widths):
    ctx,p,v,state,run=case();adj=ctx.adjacency;adj.paddedJ=adj.paddedJ.to(widths[0]);adj.edgeOffsets=adj.edgeOffsets.to(widths[1]);adj.numNeighbors[2]=0;adj.paddedJ[1]=adj.paddedJ[2]
    def strided(x):
        s=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);s[...,0]=x.detach();return s[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(ctx,p,v,run)
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);results=[bars(run(v),v,torch.ones_like(v[1])) for _ in range(3)]
        for a,b in zip(results[0],results[-1]):torch.testing.assert_close(a,b,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);seed=torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype)
    assert all(not g.count_nonzero() for g in bars(y,v,seed))
    y=run(v);adj.paddedJ=adj.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


def test_public_raw_zero_and_linear_shortcuts(monkeypatch):
    import warpSPH.modules.reconstruction.diagnostics as diagnostics
    ctx,p,v,state,run=case(policy=1);st,cfg=state(v);monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    monkeypatch.setattr(diagnostics,'reconstructionInputs',lambda *args:(_ for _ in ()).throw(AssertionError('Raw reads gradients')))
    p.velocityPairPolicy=0;y=computePairPhiMean(SimpleNamespace(state=st,adjacency=ctx.adjacency),cfg,p)
    assert not y.count_nonzero();assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))
    p.velocityPairPolicy=1;monkeypatch.setattr(diagnostics,'reconstructionInputs',lambda *args:(p,v[2],v[3]))
    y=computePairPhiMean(SimpleNamespace(state=st,adjacency=ctx.adjacency),cfg,p)
    close(y,torch.ones_like(y));assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))


@pytest.mark.parametrize('dim',[1,2,3])
def test_capture_primal_reverse_jvp(dim,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,p,v,state,run=case(dim);directions=tuple(x.detach().sin()*.01 for x in v)
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[2].add_(.03);v[3].mul_(1.02);v[1].mul_(.99)
    graph.replay();torch.cuda.synchronize()
    for a,b in zip(captured,outputs()):close(a,b)


@pytest.mark.parametrize('corrected',[False,True])
@pytest.mark.parametrize('dim',[1,2,3])
def test_public_gradient_balsara_composition(monkeypatch,corrected,dim):
    from warpSPH.modules.reconstruction.gradient import reconstructionInputs
    ctx,p,v,state,run=case(dim);st,cfg=state(v);st.soundspeeds=torch.ones_like(st.supports)*1.4;cfg.n_h=1.5;cfg.supportMode=sph.SupportScheme.SuperSymmetric
    p.correctReconstructionGradient=corrected;monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def control(values):
        st,cfg=state(values);st.soundspeeds=torch.ones_like(st.supports)*1.4;cfg.n_h=1.5;cfg.supportMode=sph.SupportScheme.SuperSymmetric
        resolved,j,b=reconstructionInputs(st,cfg,p,ctx.adjacency)
        return taped((*values[:2],j,b,*values[4:]),ctx,resolved)
    a=computePairPhiMean(SimpleNamespace(state=st,adjacency=ctx.adjacency),cfg,p);b=control(v);close(a,b)
    seed=a.detach().cos()
    for x,y in zip(bars(a,v,seed),bars(b,v,seed)):close(x,y)
    direction=tuple(x.detach().cos()*.01 for x in v);g=bars(computePairPhiMean(SimpleNamespace(state=st,adjacency=ctx.adjacency),cfg,p),v,seed)
    with torch.autograd.forward_ad.dual_level():
        dual=tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction));ds,dc=state(dual);ds.soundspeeds=torch.ones_like(ds.supports)*1.4;dc.n_h=1.5;dc.supportMode=sph.SupportScheme.SuperSymmetric
        tangent=torch.autograd.forward_ad.unpack_dual(computePairPhiMean(SimpleNamespace(state=ds,adjacency=ctx.adjacency),dc,p)).tangent
    close((seed*tangent).sum(),sum((x*t).sum() for x,t in zip(g,direction)))


@pytest.mark.parametrize('empty',[False,True])
def test_empty_rows_and_input_version_guard(empty):
    ctx,p,v,state,run=case();ctx.adjacency.numNeighbors.zero_()
    if empty:
        st,cfg=state(v);st=replace(st,positions=v[0][:0],supports=v[1][:0],masses=v[7][:0],densities=v[8][:0],kinds=st.kinds[:0]);st.velocities=v[6][:0]
        adj=sph.AdjacencyList(None,ctx.adjacency.paddedJ[:0],ctx.adjacency.numNeighbors[:0],ctx.adjacency.edgeOffsets[:0],0,0,numEdges=0)
        y=mean_phi(st,cfg,p,adj,v[2][:0],v[3][:0])
    else:y=run(v)
    assert not y.count_nonzero();assert all(not g.count_nonzero() for g in bars(y,v,torch.ones_like(y)))
    y=run(v)
    with torch.no_grad():v[2].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y.sum(),v,allow_unused=True)



def test_implicit_csr_and_existing_hashmap_input():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    from warpSPHCore.radiusSearch.native import radiusSearch
    ctx,p,v,state,run=case();st,cfg=state(v)
    adj=radiusSearch(st,cfg.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native')
    grid=buildCompactHashMap(st.positions.detach(),st.positions.detach(),st.supports.detach(),st.supports.detach(),cfg.domain.periodic,cfg.domain,mode=sph.SupportScheme.SuperSymmetric)
    expected=run(v,adj);seed=expected.detach().cos();expected_g=bars(expected,v,seed)
    for adjacency in (None,grid):
        y=mean_phi(st,cfg,p,adjacency,v[2],v[3]);close(y,expected)
        for a,b in zip(bars(y,v,seed),expected_g):close(a,b)
