"""Frontend material/device-time meshless operators on the shared native core."""
from dataclasses import replace
from types import SimpleNamespace
import os
import pytest
import torch
import warpSPHCore as sph
from warpSPHCore.mfm import MeshlessWarp
from warpSPH.modules.meshless.operators import computeRates
from warpSPH.modules.meshless.primitives import refreshPrimitives
from warpSPH.modules.eos.conserved import idealGasPrimitives

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
DTYPE=sph.get_torch_precision()


def fixture(dim, *, chunks=0):
    n=9 if dim<3 else 4
    axis=torch.arange(n,dtype=DTYPE,device=DEVICE)/n
    x=axis[:,None] if dim==1 else torch.cartesian_prod(*([axis]*dim))
    x=(x+.012*torch.sin(torch.arange(x.numel(),device=DEVICE,dtype=DTYPE).reshape_as(x)))%1
    h=torch.full((len(x),),min(.7,3./n),device=DEVICE,dtype=DTYPE)
    domain=sph.DomainDescription(h.new_zeros(dim),h.new_ones(dim),torch.ones(dim,dtype=torch.bool,device=DEVICE),dim)
    p=sph.ParticleState(x,h,torch.ones_like(h),torch.zeros(len(x),device=DEVICE,dtype=torch.int32),torch.ones_like(h))
    if chunks:
        from warpSPHCore.radiusSearch import RowChunkPolicy,buildChunkedVerletList
        adj=buildChunkedVerletList(p,domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=(len(x)+chunks-1)//chunks,bytesPerEdge=4+h.element_size()),supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
        assert len(adj.chunks)==chunks
    else:
        from warpSPHCore.radiusSearch.native import radiusSearch
        adj=radiusSearch(p,domain,mode=sph.SupportScheme.SuperSymmetric,backend='native')
        adj.paddedJ=adj.paddedJ.to(sph.get_torch_index_dtype())
        adj.edgeOffsets=adj.edgeOffsets.to(sph.get_torch_offset_dtype())
    return p,domain,adj


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('mode,order,guard,timecentred', [('MFM',1,0,True),('MFV',2,0,True),('MFV',2,2,False),('MFM',2,4,True)])
def test_material_flux_reconstruction_and_conservation(monkeypatch,dim,mode,order,guard,timecentred):
    p,domain,adj=fixture(dim)
    geoms={b:MeshlessWarp.build(p.positions,p.supports,domain,sph.KernelFunctions.B7,adjacency=adj,closure='none',backend=b) for b in ('warp','native')}
    ids=(torch.arange(len(p.supports),device=DEVICE)%3==0).to(torch.int32)
    rho=1+.1*torch.sin(torch.arange(len(ids),device=DEVICE,dtype=DTYPE))
    vel=.2*torch.cos(7*p.positions)
    pressure=.3+torch.cos(2*p.positions[:,0]).square()
    gamma=torch.where(ids==0,torch.full_like(rho,1.4),torch.full_like(rho,5/3))
    results={}
    for backend,geom in geoms.items():
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        assert geom.execution_backend==backend
        geom.lam=.001*torch.sin(p.positions*5)
        geom.closure_cap=.01
        results[backend]=computeRates(geom,rho,vel,pressure,gamma,dt=rho.new_tensor([.003]),materials=ids,mode=mode,order=order,faceGuard=guard,timeCentredFrame=timecentred,massFluxLimit=.001)
    eps=torch.finfo(DTYPE).eps
    torch.testing.assert_close(results['native'],results['warp'],rtol=128*eps,atol=128*eps*results['warp'].abs().max().item())
    rate=results['native'];tolerance=len(ids)*64*eps*rate.abs().max()
    assert rate.sum(0).abs().max()<tolerance
    for material in (0,1):assert rate[ids==material,0].sum().abs()<tolerance
    if mode=='MFM':assert torch.count_nonzero(rate[:,0])==0


@pytest.mark.parametrize('chunks',[1,2,4])
def test_chunked_native_geometry_flux_and_closure(monkeypatch,chunks):
    p,domain,adj=fixture(2,chunks=chunks)
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        geom=MeshlessWarp.build(p.positions,p.supports,domain,sph.KernelFunctions.Wendland4,adjacency=adj,backend=backend,closure='project',closure_solver='cg',cg_tol=1e-5,cg_iters=100)
        rho=torch.ones_like(p.supports);vel=.1*torch.sin(6*p.positions);pressure=1+.05*p.positions[:,0]
        results.append((geom,computeRates(geom,rho,vel,pressure,1.4,dt=.001,mode='MFV')))
    eps=torch.finfo(DTYPE).eps
    torch.testing.assert_close(results[1][0].volume,results[0][0].volume,rtol=64*eps,atol=64*eps)
    torch.testing.assert_close(results[1][1],results[0][1],rtol=128*eps,atol=128*eps*results[0][1].abs().max().item())


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('material',[False,True])
def test_conserved_primitives_and_diagnostics_keep_floors(monkeypatch,dim,material):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    mass=torch.tensor([1.,2.,1e-31],device=DEVICE,dtype=DTYPE)
    vel=torch.zeros(3,dim,device=DEVICE,dtype=DTYPE);vel[:2]=.2
    energy=torch.tensor([2.,3.,1e-31],device=DEVICE,dtype=DTYPE)
    Q=torch.cat((mass[:,None],mass[:,None]*vel,energy[:,None]),1)
    volume=torch.tensor([.5,1.,1.],device=DEVICE,dtype=DTYPE)
    gamma=torch.tensor([1.4,5/3,1.4],device=DEVICE,dtype=DTYPE) if material else 1.4
    state=SimpleNamespace(Q=Q)
    refreshPrimitives(state,SimpleNamespace(volume=volume),gamma,24.,dim)
    rho=mass/volume;v=Q[:,1:-1]/mass[:,None];u=energy/mass-.5*v.square().sum(1)
    pressure=(gamma-1)*rho*u
    if not material:pressure=pressure.clamp_min(1e-30)
    eps=torch.finfo(DTYPE).eps
    for got,want in ((state.densities,rho),(state.velocities,v),(state.pressures,pressure),(state.internalEnergies,energy/mass.clamp_min(1e-30)-.5*v.square().sum(1))):
        torch.testing.assert_close(got,want,rtol=16*eps,atol=16*eps)


def test_native_geometry_and_rates_dispatch_without_warp(monkeypatch):
    import warp as wp
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    p,domain,adj=fixture(2)
    def forbidden(*a,**kw):pytest.fail('Warp launch in fully native meshless numerical route')
    monkeypatch.setattr(wp,'launch',forbidden)
    geom=MeshlessWarp.build(p.positions,p.supports,domain,sph.KernelFunctions.Wendland2,backend='native',closure='project',closure_solver='mg',mg_max_coarse=4,adjacency=adj,cg_iters=100,cg_tol=1e-5)
    rho=torch.ones_like(p.supports);vel=.1*torch.sin(p.positions*6);pressure=1+.1*p.positions[:,0]
    rate=computeRates(geom,rho,vel,pressure,1.4,dt=rho.new_tensor([.001]),mode='MFV')
    assert torch.isfinite(rate).all()
    assert torch.isfinite(geom.timestep(rho,vel,pressure,1.4)).all()
    Q=torch.cat((rho[:,None]*geom.volume[:,None],rho[:,None]*geom.volume[:,None]*vel,(pressure/.4+.5*rho*vel.square().sum(1))[:,None]*geom.volume[:,None]),1)
    refreshPrimitives(SimpleNamespace(Q=Q),geom,1.4,24.,2)


def test_shared_ideal_gas_keeps_gamma_derivatives(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    Q=torch.tensor([[1.,.1,.2,3.],[2.,.3,.4,5.]],dtype=torch.float64,requires_grad=True)
    V=torch.tensor([.8,1.2],dtype=torch.float64,requires_grad=True)
    gamma=torch.tensor([1.4,5/3],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda q,v,g:idealGasPrimitives(q,v,g,returnEnergy=True),(Q,V,gamma))
    with torch.autograd.forward_ad.dual_level():
        g=torch.autograd.forward_ad.make_dual(gamma.detach(),torch.ones_like(gamma))
        result=idealGasPrimitives(Q.detach(),V.detach(),g)
        assert torch.autograd.forward_ad.unpack_dual(result[2]).tangent is not None


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA stream and graph execution')
def test_device_timestep_and_materials_follow_captured_stream(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    p,domain,adj=fixture(2)
    geom=MeshlessWarp.build(p.positions,p.supports,domain,sph.KernelFunctions.Wendland2,adjacency=adj,backend='native',closure='none')
    rho=torch.ones_like(p.supports);vel=.3*torch.sin(p.positions*6);pressure=1+.1*p.positions[:,0]
    dt=rho.new_tensor([.001]);gamma=torch.full_like(rho,1.4)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        computeRates(geom,rho,vel,pressure,gamma,dt=dt,mode='MFV')
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):result=computeRates(geom,rho,vel,pressure,gamma,dt=dt,mode='MFV')
        dt.mul_(2);gamma.add_(.03);graph.replay()
        expected=computeRates(geom,rho,vel,pressure,gamma,dt=dt,mode='MFV')
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(result,expected,rtol=0,atol=0)


@pytest.mark.parametrize('mode',['MFM','MFV'])
@pytest.mark.parametrize('material',[False,True])
def test_expanding_cold_pair_preserves_physical_vacuum_in_retry(monkeypatch,mode,material):
    x=torch.tensor([[-.2],[.2]],device=DEVICE,dtype=DTYPE);h=torch.ones(2,device=DEVICE,dtype=DTYPE)
    domain=sph.DomainDescription(h.new_tensor([-1.]),h.new_tensor([1.]),torch.zeros(1,device=DEVICE,dtype=torch.bool),1)
    adj=sph.AdjacencyList(None,torch.tensor([0,1,0,1],device=DEVICE,dtype=sph.get_torch_index_dtype()),
        torch.full((2,),2,device=DEVICE,dtype=torch.int32),torch.tensor([0,2],device=DEVICE,dtype=sph.get_torch_offset_dtype()),2,2,numEdges=4)
    gamma=h.new_tensor([1.4,5/3]) if material else 1.4
    ids=torch.tensor([0,1],device=DEVICE,dtype=torch.int32) if material else None
    for owner in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',owner)
        geom=MeshlessWarp.build(x,h,domain,sph.KernelFunctions.CubicSpline,adjacency=adj,closure='none',backend=owner)
        result=computeRates(geom,h,h.new_tensor([[-1.],[1.]]),h*1e-8,gamma,
            materials=ids,mode=mode,order=1,dt=0.,retry=True)
        torch.testing.assert_close(result,torch.zeros_like(result),rtol=0,atol=0)
