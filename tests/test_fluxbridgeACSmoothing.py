"""Independent AC-2L fluid pair sums and analytic wall completion."""
import math
from types import SimpleNamespace as NS
import pytest
import torch
from warpSPHCore import KernelFunctions,SupportScheme,buildVerletList
from warpSPHCore.type_config import get_torch_precision
from warpSPH.configurations import ArtificialCompressibleSPHConfig
from warpSPH.modules.artificialCompressible.pressureSmoothing import computePressureSmoothing
from warpSPHBoundaries.validation.acsph import area_moments
from warpSPHBoundaries.validation.execution import ResidentExecution


def fixture(device,field):
    dtype=get_torch_precision();f=lambda v:torch.tensor(v,dtype=dtype,device=device)
    index=torch.arange(64,dtype=dtype,device=device)
    x=torch.stack(((index%8+.5)/8,(index//8+.5)/8),1)
    p=2.-2*x[:,1]
    if field=='quadratic':p=p+.13*x[:,0]**2+.07*x[:,0]*x[:,1]
    st=NS(positions=x,supports=torch.full((64,),.5,dtype=dtype,device=device),pressures=p,
        velocities=torch.zeros_like(x),densities=torch.full_like(p,2.),masses=torch.full_like(p,2/64),kinds=torch.zeros(64,dtype=torch.int32,device=device))
    cfg=NS(kernel=KernelFunctions.Wendland2,dim=2,dx=.125,domain=NS(dim=2,min=f([-.5,-.5]),max=f([1.5,1.5]),periodic=torch.zeros(2,dtype=torch.bool,device=device)))
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.;sc.gravityConfig.active=True;sc.gravityConfig.direction=[0.,-1.];sc.gravityConfig.magnitude=1.
    sc.fluxbridgeDomain=(f([0.,0.]),f([1.,1.]));sc.fluxbridgeOffset=0.;sc.fluxbridgeCellCapacity=512
    return st,cfg,sc,buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)


def oracle(st,sc):
    x=st.positions.cpu().double();p=st.pressures.cpu().double();a=torch.tensor([0.,-2.],dtype=torch.float64)
    M=[torch.tensor(area_moments(q,.5,hi=(1.,1.),order=128),dtype=torch.float64) for q in x.tolist()]
    gradient=[];pairs=[]
    for i in range(64):
        C=M[i][2:6].reshape(2,2).T.clone();F=C@a;row=[]
        for j in range(64):
            d=x[i]-x[j];r=float(d.norm());z=r/.5
            if r==0 or z>=1:continue
            grad=-140/(math.pi*.5**3)*z*(1-z)**3*d/r
            C+=torch.outer(grad,-d)/64;F+=(p[j]-p[i])*grad/64;row.append((j,d,grad,r))
        gradient.append(torch.linalg.pinv(C,rtol=2*torch.finfo(st.positions.dtype).eps)@F);pairs.append(row)
    g=torch.stack(gradient);D=torch.zeros(64,dtype=torch.float64)
    for i,row in enumerate(pairs):
        for j,d,grad,r in row:
            psi=-(g[i]+g[j])-2*(p[j]-p[i])*d/(r+1e-14*.5)**2
            D[i]+=(psi@grad)/64
        D[i]+=(a-g[i])@M[i][:2]
    return g,D


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('field',['hydrostatic','quadratic'])
def test_ac2l_completed_gradient_flux_and_reuse(device,field):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    st,cfg,sc,adj=fixture(device,field)
    action=lambda:computePressureSmoothing(st,cfg,sc,adj)
    got=action();wall=sc._fluxbridgeWall
    assert wall.batch.values.shape==(64,9) and wall.batch.work_storage.capacity==0
    assert set(wall.outputs)=={'pressure_rate','ac_momentum','pressure_smoothing'}
    ptr=got.data_ptr()
    expected_g,expected_D=oracle(st,sc)
    budget=1e-5 if st.positions.dtype==torch.float32 else 1e-10
    with ResidentExecution(device,precision=str(st.positions.dtype).split('.')[-1],allocations=True):got=action()
    for actual,expected in ((wall.output_views['ac_momentum'],expected_g),(got,expected_D)):
        assert ((actual.cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
    if field=='hydrostatic':
        assert got.abs().max()<budget
        assert (wall.output_views['ac_momentum']-st.positions.new_tensor([0.,-2.])).abs().max()<budget
    # No gradient/moment cache may bake in a pressure field. D^p stays live
    # independently of the acceleration output through subsequent residuals.
    st.pressures.mul_(-.5)
    expected_g,expected_D=oracle(st,sc)
    with ResidentExecution(device,precision=str(st.positions.dtype).split('.')[-1],allocations=True):got=action()
    assert ((got.cpu().double()-expected_D).abs()/(1+expected_D.abs())).max()<budget
    assert got.data_ptr()==ptr
    wall.batch.check()
