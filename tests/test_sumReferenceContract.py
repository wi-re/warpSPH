"""Native sum admission and scalar/weighted reverse against actual Warp."""
from dataclasses import replace
import pytest,torch
import warpSPHCore as sph
from _sum_contract import case


def compare(v,run,p=None):
    for weighted in (False,True):
        a=run(v,**({} if p is None else {'properties':p}),backend='native')
        b=run(v,**({} if p is None else {'properties':p}),backend='warp')
        tolerance=2e-6 if a.dtype==torch.float32 else 2e-12
        torch.testing.assert_close(a,b,rtol=tolerance,atol=tolerance,equal_nan=True)
        seed=torch.linspace(-.3,.7,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a) if weighted else torch.ones_like(a)
        ga=torch.autograd.grad(a,v,seed,allow_unused=True);gb=torch.autograd.grad(b,v,seed,allow_unused=True)
        for k,(x,y,z) in enumerate(zip(ga,gb,v)):
            torch.testing.assert_close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y,rtol=tolerance,atol=tolerance,equal_nan=True,msg=lambda message:f'role {k}: {message}')


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('rank',[0,1,2])
def test_all_kernel_field_ranks_and_reverse(kernel,dimension,rank):
    *_,v,states,run=case(dimension,rank,kernel)
    compare(v,run)


@pytest.mark.parametrize('direction',list(sph.OperationDirection))
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_direction_and_support_policies(direction,support):
    q,r,d,p,g,v,states,run=case(support=support)
    compare(v,run,replace(p,operationMode=direction))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('crk',[False,True])
@pytest.mark.parametrize('separation',['self','ultratiny','clamped','epsilon','near','cutoff','outside','interior'])
def test_raw_kernel_gate_boundaries(kernel,dimension,crk,separation):
    q,r,d,p,g,v,states,run=case(dimension,kernel=kernel,crk=crk);v=list(v)
    eps=1e-7 if v[0].dtype==torch.float32 else 1e-15
    delta={'self':0.,'ultratiny':eps*1e-9,'clamped':eps*.85,'epsilon':eps,'near':eps*10,'cutoff':.8,'outside':.81,'interior':.56}[separation]
    d.periodic.zero_();v[0]=torch.zeros_like(v[0]);v[0][:,0]=delta;v[1]=torch.zeros_like(v[1])
    v[2]=torch.full_like(v[2],.8);v[3]=torch.full_like(v[3],.8);v[10]=torch.ones_like(v[10]);v[11]=torch.zeros_like(v[11])
    v[16]=torch.arange(1,5,device=v[16].device,dtype=v[16].dtype)
    compare(tuple(x.detach().requires_grad_() for x in v),run)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('rank',[0,1,2])
def test_reference_actual_field_gradcheck_and_scope(kernel,rank):
    if sph.get_torch_precision()!=torch.float64:pytest.skip('Actual reference finite differences require FP64')
    D=1+list(sph.KernelFunctions).index(kernel)%3
    q,r,d,p,g,v,states,run=case(D,rank,kernel)
    assert torch.autograd.gradcheck(lambda f:run((*v[:16],f),backend='warp'),(v[16],),fast_mode=True,nondet_tol=1e-12 if v[16].is_cuda else 0.)


def test_calibration_flags_and_reference_forward_scope():
    q,r,d,p,g,v,states,run=case()
    compare(v,run,replace(p,calibrateNormalization=True,n_h=1.8,positiveDivergence=True))
    with torch.autograd.forward_ad.dual_level():
        dual=(*v[:16],torch.autograd.forward_ad.make_dual(v[16],torch.ones_like(v[16])))
        with pytest.raises(NotImplementedError,match='JVPSpec'):run(dual,backend='warp')


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('support_value',[0.,-.8])
@pytest.mark.parametrize('crk',[False,True])
def test_nonpositive_support_gate_and_zero_seed_replay(kernel,dimension,support_value,crk):
    q,r,d,p,g,v,states,run=case(dimension,kernel=kernel,crk=crk);v=list(v)
    v[2]=torch.full_like(v[2],support_value).requires_grad_();v[3]=torch.full_like(v[3],support_value).requires_grad_()
    compare(tuple(v),run)


def test_masked_singular_rows_and_unread_nonfinite_weights():
    q,r,d,p,g,v,states,run=case(kernel=sph.KernelFunctions.ViscosityKernel);v=list(v)
    v[0]=torch.zeros_like(v[0]);v[1]=torch.zeros_like(v[1]);d.periodic.zero_()
    # No admitted query rows: the reference bypasses the singular kernel.
    q.kinds.fill_(2)
    v=tuple(x.detach().requires_grad_() for x in v)
    compare(v,run,replace(p,operationMode=sph.OperationDirection.FluidToFluid))
    # Apparent volumes and physical weights are read but unused by the sum.
    q,r,d,p,g,v,states,run=case();v=list(v)
    for k in (4,5,6,7,14,15):v[k]=torch.full_like(v[k],float('nan')).requires_grad_()
    compare(tuple(v),run)
