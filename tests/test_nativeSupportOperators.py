"""Support moments/calibration against Warp and independent radial equations."""
from dataclasses import replace
import os
import pytest
import torch
import warpSPHCore as sph
from warpSPH.modules.adaptiveSupport.wp_omega import computeOmegaWarp
from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
DTYPE=sph.get_torch_precision()
SUPPORTS=[sph.SupportScheme.Gather,sph.SupportScheme.Scatter,sph.SupportScheme.MeanSymmetric,
          sph.SupportScheme.KernelMeanSymmetric,sph.SupportScheme.SuperSymmetric,sph.SupportScheme.PartialSymmetric]


def fixture(dim):
    gen=torch.Generator().manual_seed(583+dim)
    rnd=lambda shape:torch.rand(shape,generator=gen,dtype=DTYPE).to(DEVICE)
    def state(n):
        x=rnd((n,dim));h=.4+.3*rnd((n,));mass=.7+.2*rnd((n,));rho=1+.2*rnd((n,))
        return sph.ParticleState(x,h,mass,torch.arange(n,device=DEVICE,dtype=torch.int32)%3,rho)
    q,r=state(7),state(11);r.positions[0]=q.positions[0]
    domain=sph.DomainDescription(q.positions.new_zeros(dim),q.positions.new_ones(dim),torch.ones(dim,device=DEVICE,dtype=torch.bool),dim)
    counts=torch.full((7,),11,dtype=torch.int32,device=DEVICE);counts[2]=0
    offsets=5+torch.arange(7,device=DEVICE,dtype=sph.get_torch_offset_dtype())*11
    ids=torch.cat((torch.full((5,),-1,device=DEVICE,dtype=sph.get_torch_index_dtype()),torch.arange(11,device=DEVICE,dtype=sph.get_torch_index_dtype()).repeat(7)))
    adj=sph.AdjacencyList(None,ids,counts,offsets,7,11,numEdges=77)
    return q,r,domain,adj


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',SUPPORTS)
@pytest.mark.parametrize('direction',[sph.OperationDirection.TrueAllToToAll,sph.OperationDirection.AllToAll,sph.OperationDirection.FluidToFluid])
def test_support_modes_masks_empty_rows_and_distinct_populations(monkeypatch,dim,support,direction):
    q,r,domain,adj=fixture(dim)
    kernel=(sph.KernelFunctions.Wendland2,sph.KernelFunctions.B7,sph.KernelFunctions.B8)[dim-1]
    props=sph.OperationProperties(kernel=kernel,supportMode=support,operationMode=direction)
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        values=computePsi0Warp(q,props,domain,adjacency=adj,referenceParticles=r)
        omega=computeOmegaWarp(q,props,domain,adjacency=adj,referenceParticles=r)
        results.append((*values,omega))
    tolerance=2e-4 if DTYPE==torch.float32 else 3e-11
    for actual,expected in zip(results[1],results[0]):
        torch.testing.assert_close(actual,expected,rtol=tolerance,atol=1e-6 if DTYPE==torch.float32 else 3e-12)
    assert results[1][0][2]==0 and results[1][1][2]==0 and results[1][2][2]==(0 if direction==sph.OperationDirection.FluidToFluid else 1)


@pytest.mark.parametrize('dim',[1,2,3])
def test_gather_omega_matches_independent_wendland_derivative(monkeypatch,dim):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,domain,adj=fixture(dim)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
                                  operationMode=sph.OperationDirection.TrueAllToToAll)
    actual=computeOmegaWarp(q,props,domain,adjacency=adj,referenceParticles=r)
    dx=q.positions[:,None]-r.positions[None]
    dx=torch.remainder(dx+.5,1)-.5
    radius=dx.norm(dim=2);h=q.supports[:,None];x=radius/h
    exponent=3 if dim==1 else 4
    z=(1-x).clamp_min(0)
    f=z**exponent*(1+exponent*x)
    derivative=-exponent*(exponent+1)*x*z**(exponent-1)
    C=(1.25,7/torch.pi,21/(2*torch.pi))[dim-1]
    dh=-C/h**(dim+1)*(dim*f+x*derivative)
    expected=1-(-h/(q.densities[:,None]*dim)*r.masses[None]*dh).sum(1)
    expected[2]=1
    torch.testing.assert_close(actual,expected,rtol=2e-5 if DTYPE==torch.float32 else 2e-12,atol=2e-5 if DTYPE==torch.float32 else 2e-12)


@pytest.mark.parametrize('index_dtype',[torch.int32,torch.int64])
@pytest.mark.parametrize('offset_dtype',[torch.int32,torch.int64])
def test_native_support_independent_address_widths(monkeypatch,index_dtype,offset_dtype):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,domain,adj=fixture(2)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland4,supportMode=sph.SupportScheme.Gather)
    expected=computePsi0Warp(q,props,domain,adjacency=adj,referenceParticles=r)
    wide=replace(adj,paddedJ=adj.paddedJ.to(index_dtype),edgeOffsets=adj.edgeOffsets.to(offset_dtype))
    for actual,reference in zip(computePsi0Warp(q,props,domain,adjacency=wide,referenceParticles=r),expected):
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)


@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.B7])
def test_lattice_and_shell_calibration_keep_reference_precision(monkeypatch,kernel):
    from warpSPH.modules.adaptiveSupport.wp_psi import generatePSILut_warp
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        results.append(generatePSILut_warp(kernel,2.,6.,17))
    for actual,expected in zip(results[1],results[0]):
        torch.testing.assert_close(actual,expected,rtol=2e-5 if DTYPE==torch.float32 else 2e-12,atol=2e-5 if DTYPE==torch.float32 else 2e-12)


def test_native_omega_geometry_backward_and_forward(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,domain,adj=fixture(2)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    q.positions.requires_grad_()
    value=computeOmegaWarp(q,props,domain,adjacency=adj,referenceParticles=r)
    assert torch.isfinite(torch.autograd.grad(value,q.positions,torch.ones_like(value))[0]).all()
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(q.supports,torch.ones_like(q.supports))
        result=computeOmegaWarp(replace(q,positions=q.positions.detach(),supports=dual),props,domain,adjacency=adj,referenceParticles=r)
        assert torch.isfinite(torch.autograd.forward_ad.unpack_dual(result).tangent).all()


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA stream and graph execution')
def test_native_support_current_stream_graph_and_cold_samples(monkeypatch):
    from warpSPH.modules.adaptiveSupport.native.nt_support import samples
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,domain,adj=fixture(2);props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        computePsi0Warp(q,props,domain,adjacency=adj,referenceParticles=r)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):result=computePsi0Warp(q,props,domain,adjacency=adj,referenceParticles=r)
        q.supports.mul_(.98);graph.replay()
        expected=computePsi0Warp(q,props,domain,adjacency=adj,referenceParticles=r)
        gradient=samples(props.kernel,2,65,DEVICE,DTYPE)[0]
    torch.cuda.current_stream().wait_stream(stream)
    for a,b in zip(result,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert torch.isfinite(gradient).all() and gradient[-1]==0


def test_support_normalization_uses_the_shared_lattice_calibration(monkeypatch):
    q,r,domain,adj=fixture(2)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        calibrateNormalization=True,n_h=3.)
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        results.append((*computePsi0Warp(q,props,domain,adjacency=adj,referenceParticles=r),
            computeOmegaWarp(q,props,domain,adjacency=adj,referenceParticles=r)))
    for actual,expected in zip(results[1],results[0]):
        torch.testing.assert_close(actual,expected,rtol=2e-4 if DTYPE==torch.float32 else 3e-11,atol=1e-6 if DTYPE==torch.float32 else 3e-12)
