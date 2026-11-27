from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
import warp as wp
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPHBoundaries.validation.execution import ResidentExecution
from warpSPHBoundaries.validation.power5 import _oracle_samples,rule
from warpSPH.enumTypes import ViscosityTerm
from warpSPHCore import KernelFunctions
from warpSPH.configurations.moduleConfigurations.gravity import GravityType


def fixture(device,precision,law,closure,bc):
 dtype=getattr(torch,precision);f=lambda x:torch.tensor(x,dtype=dtype,device=device)
 state=SimpleNamespace(positions=f([[-.2,-.85],[-.88,-.86],[0.,0.]]),supports=f([.4]*3),masses=f([.01]*3),densities=f([1.,.97,1.02]),velocities=f([[.3,-.5],[.1,-.2],[.3,.4]]),kinds=torch.zeros(3,dtype=torch.int32,device=device))
 config=SimpleNamespace(domain=SimpleNamespace(min=f([-1.5,-1.5]),max=f([1.5,1.5]),periodic=torch.zeros(2,dtype=torch.bool,device=device)),dx=.1,kernel=KernelFunctions.Wendland2)
 scheme=SimpleNamespace(fluxbridgeProjection=True,fluxbridgeDomain=(f([-1.,-1.]),f([1.,1.])),fluxbridgeOffset=0.,fluxbridgeCellCapacity=512,fluid=SimpleNamespace(restDensity=1.,fixedSoundSpeed=10.),surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3),gravityConfig=SimpleNamespace(active=True,type=GravityType.Directional,direction=[0.,-1.],magnitude=9.81),diffusionParams=SimpleNamespace(inviscid=False,inviscidAlpha=.01,viscidNu=.017,viscousTerm=ViscosityTerm.morris1997 if law=='morris' else ViscosityTerm.monaghanGingold),analyticWallMass=.93,wallViscosityClosure=closure,fluxbridgeWallBC=bc,complementMoments=False,morrisCalibration=1.,alphaCalibration=1.)
 return state,config,scheme


def solid_integral(q,h,law,velocity,order=192):
 # Independent refined polar area rules: full disk minus two tank triangles.
 r,wr=rule(order);t,wt=rule(order);th=2*np.pi*t
 xx,yy=r[None,:]*np.cos(th[:,None]),r[None,:]*np.sin(th[:,None])
 if law=='morris':K=-140/np.pi*r*r*(1-r)**3/(r*r+.0025)
 else:K=-140/np.pi*(1-r)**3/(r*r)
 weights=2*np.pi*wt[:,None]*wr[None,:]*r[None,:]*K
 def contract(x,y,w):
  vx,vy=velocity(h*x,h*y)
  if law=='morris':return np.array([np.sum(w*vx),np.sum(w*vy)])/h**2
  return np.array([np.sum(w*x*(x*vx+y*vy)),np.sum(w*y*(x*vx+y*vy))])/h**2
 value=contract(xx,yy,weights)
 for v in ([[-1,-1],[1,-1],[1,1]],[[-1,-1],[1,1],[-1,1]]):
  vertices=(np.array(v)-q)/h
  nodes,w=_oracle_samples(tuple(map(tuple,vertices)),(0.,0.),order,'w2','viscosity_morris' if law=='morris' else 'viscosity_alpha')
  value-=contract(nodes[0],nodes[1],w[0])
 return np.asarray(value,dtype=float)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('law',['morris','alpha'])
@pytest.mark.parametrize('bc',['freeSlip','noSlip'])
def test_mirror(device,precision,law,bc):
 if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
 state,config,scheme=fixture(device,precision,law,'alphaMirror',bc)
 resolveFluxBridgeWall(state,config,scheme)  # compile shaders outside execution guards
 scheme._fluxbridgeWall=None
 with ResidentExecution(device,precision=precision):wall=resolveFluxBridgeWall(state,config,scheme)
 expected=[]
 for i,q in enumerate(state.positions.cpu().numpy()):
  v=state.velocities[i].cpu().numpy();n=wall.normal.numpy()[i,:2]
  relative=2*np.dot(v,n)*n if bc=='freeSlip' else 2*v
  moment=solid_integral(q,float(state.supports[i]),law,lambda x,y:(np.full_like(x,relative[0]),np.full_like(y,relative[1])))
  factor=2*scheme.diffusionParams.viscidNu*scheme.analyticWallMass if law=='morris' else 8*scheme.diffusionParams.viscidNu*scheme.analyticWallMass/float(state.densities[i])
  expected.append(factor*moment)
 with ResidentExecution(device,precision=precision):actual=wall.viscosity(state,False)
 budget=1e-5 if precision=='float32' else 1e-10
 np.testing.assert_allclose(actual.cpu().numpy(),expected,atol=budget,rtol=budget)
 assert float((actual*state.velocities).sum(1).max())<=budget
 assert wall.batch.work_storage.capacity==0


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('law',['morris','alpha'])
@pytest.mark.parametrize('near_wall',['ordinary','close','crossed'])
def test_quadratic_no_slip_balance(device,precision,law,near_wall):
 if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
 state,config,scheme=fixture(device,precision,law,'noslipMoment','noSlip')
 if near_wall!='ordinary':state.positions[0,1]=-.995 if near_wall=='close' else -1.0001
 resolveFluxBridgeWall(state,config,scheme)  # compile shaders outside execution guards
 scheme._fluxbridgeWall=None
 with ResidentExecution(device,precision=precision):wall=resolveFluxBridgeWall(state,config,scheme)
 a=np.array([.7,.2]);L=np.array([.3,-.2]);n=wall.normal.numpy()[:,:2];distance=wall.distance.numpy()
 velocities=[];expected=[];fluid=[]
 for i,q in enumerate(state.positions.cpu().numpy()):
  d=max(float(distance[i]),float(state.supports[i])/16);normal=n[i];w=a*d+.5*L*d*d
  velocities.append(w)
  def relative(x,y):
   s=d+normal[0]*x+normal[1]*y
   return w[0]-a[0]*s-.5*L[0]*s*s,w[1]-a[1]*s-.5*L[1]*s*s
  moment=solid_integral(q,float(state.supports[i]),law,relative,512 if near_wall=='crossed' else 192)
  if near_wall=='crossed':
   refined=solid_integral(q,float(state.supports[i]),law,relative,768)
   np.testing.assert_allclose(moment,refined,rtol=1e-12,atol=1e-12)
   moment=refined
  factor=2*scheme.diffusionParams.viscidNu*scheme.analyticWallMass if law=='morris' else 8*scheme.diffusionParams.viscidNu*scheme.analyticWallMass/float(state.densities[i])
  A=factor*moment;expected.append(A)
  D=np.eye(2) if law=='morris' else np.eye(2)+2*np.outer(normal,normal)
  fluid.append(scheme.diffusionParams.viscidNu*D@L-A)
 state.velocities.copy_(torch.tensor(np.array(velocities),dtype=state.positions.dtype,device=device))
 f=torch.tensor(np.array(fluid),dtype=state.positions.dtype,device=device)
 with ResidentExecution(device,precision=precision):result=wall.no_slip_viscosity(state,f)
 pointer=result.data_ptr()
 baseline=result.detach().clone()
 state.velocities.mul_(2);f.mul_(2)
 with ResidentExecution(device,precision=precision):changed=wall.no_slip_viscosity(state,f)
 assert changed.data_ptr()==pointer
 torch.testing.assert_close(changed,2*baseline,rtol=1e-5 if precision=='float32' else 1e-10,atol=1e-5 if precision=='float32' else 1e-10)
 result=baseline
 budget=1e-5 if precision=='float32' else 1e-10
 np.testing.assert_allclose(result.cpu().numpy(),expected,rtol=budget,atol=budget)
 assert wall.batch.work_storage.capacity==0


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_morris_discrete_complement_on_wall_lattice(device,precision):
 if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
 from warpSPHCore import AdjacencyList
 from warpSPHCore.type_config import index_t,offset_t
 state,config,scheme=fixture(device,precision,'morris','noslipMoment','noSlip')
 dtype=state.positions.dtype
 positions=np.array([(i*.1,j*.1-.95) for i in range(-4,5) for j in range(6)])
 N=len(positions)
 state.positions=torch.tensor(positions,dtype=dtype,device=device)
 state.supports=torch.full((N,),.4,dtype=dtype,device=device)
 state.masses=torch.full((N,),.01,dtype=dtype,device=device)
 state.densities=torch.ones(N,dtype=dtype,device=device)
 state.kinds=torch.zeros(N,dtype=torch.int32,device=device)
 state.velocities=torch.stack((state.positions[:,1]+1,(state.positions[:,1]+1).square()),1)
 scheme.complementMoments=True
 index_dtype={wp.int32:torch.int32,wp.int64:torch.int64}[index_t]
 offset_dtype={wp.int32:torch.int32,wp.int64:torch.int64}[offset_t]
 adj=AdjacencyList(None,torch.arange(N,dtype=index_dtype,device=device).repeat(N),torch.full((N,),N,dtype=torch.int32,device=device),torch.arange(N,dtype=offset_dtype,device=device)*N,N,N)
 resolveFluxBridgeWall(state,config,scheme)
 scheme._fluxbridgeWall=None
 with ResidentExecution(device,precision=precision):wall=resolveFluxBridgeWall(state,config,scheme)
 x=state.positions.cpu().numpy().astype(float);v=state.velocities.cpu().numpy().astype(float)
 h=state.supports.cpu().numpy().astype(float);mass=state.masses.cpu().numpy().astype(float)
 values=wall.batch.values.numpy().astype(float);normal=wall.normal.numpy()[:,:2].astype(float);distance=wall.distance.numpy().astype(float)
 expected=[];fluid=[];blends=[];nu=scheme.diffusionParams.viscidNu;packing=scheme.analyticWallMass
 for i in range(N):
  y=x-x[i];q2=(y*y).sum(1)/h[i]**2;u=np.maximum(1-np.sqrt(q2),0)
  K=-140/np.pi*q2*u**3/(q2+.0025)/h[i]**4
  weight=mass*K
  f=2*nu*(weight[:,None]*(v[i]-v)).sum(0);fluid.append(f)
  d=max(distance[i],h[i]/16);st=d+y@normal[i]
  S0,S1,S2=weight.sum(),(weight*st).sum(),(weight*st*st).sum()
  coverage=np.sum(mass*7/np.pi/h[i]**2*u**4*(1+4*np.sqrt(q2)))+packing*values[i,0]
  blend=np.clip((coverage-.92)/.05,0,1);blends.append(blend)
  if S0-S1/d<=0 or -S2+d*S1<=0:blend=0
  m0,mx,my,mxx,mxy,myy=values[i,7:13];nx,ny=normal[i]
  m1=nx*mx+ny*my;m2=nx*nx*mxx+2*nx*ny*mxy+ny*ny*myy
  T0=-blend*S0+(1-blend)*packing*m0
  T1=-blend*S1+(1-blend)*packing*(d*m0+m1)
  T2=blend*(-1-S2)+(1-blend)*packing*(d*d*m0+2*d*m1+m2)
  G=T1/d-T0;H=(T2-d*T1)/2
  L=(f-2*nu*G*v[i])/(nu+2*nu*H)
  A=-2*nu*(G*v[i]+H*L)
  expected.append(A if distance[i]<h[i] else np.zeros(2))
 assert min(blends)<.1 and max(blends)>.9
 f=torch.tensor(np.array(fluid),dtype=dtype,device=device)
 with ResidentExecution(device,precision=precision):result=wall.no_slip_viscosity(state,f,adj)
 budget=1e-5 if precision=='float32' else 1e-10
 np.testing.assert_allclose(result.cpu().numpy(),expected,rtol=budget,atol=budget)
 pointer=result.data_ptr();baseline=result.detach().clone()
 state.velocities.mul_(2);f.mul_(2)
 with ResidentExecution(device,precision=precision):changed=wall.no_slip_viscosity(state,f,adj)
 assert changed.data_ptr()==pointer
 torch.testing.assert_close(changed,2*baseline,rtol=budget,atol=budget)
 f.zero_()
 with ResidentExecution(device,precision=precision):damping=wall.no_slip_viscosity(state,f,adj)
 assert float((damping*state.velocities).sum(1).max())<=budget
 assert wall.batch.work_storage.capacity==0


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_actual_dambreak_rejects_nonpassive_complement(device,precision):
 if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
 import json
 from pathlib import Path
 from warpSPHCore import AdjacencyList
 from warpSPHCore.type_config import index_t,offset_t
 data=json.loads(Path(__file__).with_name('fixtures').joinpath('fluxbridge/morris-invalid-complement.json').read_text())
 state,config,scheme=fixture(device,precision,'morris','noslipMoment','noSlip');dtype=state.positions.dtype
 for name in ('positions','velocities','densities','masses','supports'):setattr(state,name,torch.tensor(data[name],dtype=dtype,device=device))
 N=len(data['positions']);state.kinds=torch.zeros(N,dtype=torch.int32,device=device)
 ed=np.array(data['edges']);lo=ed.min(axis=(0,1));hi=ed.max(axis=(0,1))
 scheme.fluxbridgeDomain=tuple(torch.tensor(z,dtype=dtype,device=device) for z in (lo,hi))
 config.domain.min=torch.tensor(lo-.5,dtype=dtype,device=device);config.domain.max=torch.tensor(hi+.5,dtype=dtype,device=device)
 scheme.fluxbridgeLatticeNormalization=True;scheme.analyticWallMass=data['packing'];scheme.diffusionParams.viscidNu=data['nu'];scheme.morrisCalibration=None
 scheme.complementMoments=True
 td={wp.int32:torch.int32,wp.int64:torch.int64}
 adj=AdjacencyList(None,torch.arange(N,dtype=td[index_t],device=device).repeat(N),torch.full((N,),N,dtype=torch.int32,device=device),torch.arange(N,dtype=td[offset_t],device=device)*N,N,N)
 wall=resolveFluxBridgeWall(state,config,scheme);f=torch.tensor(data['fluid'],dtype=dtype,device=device)
 with ResidentExecution(device,precision=precision):comp=wall.no_slip_viscosity(state,f,adj)
 comp=comp.detach().clone();wall.complement_moments=False
 with ResidentExecution(device,precision=precision):geometric=wall.no_slip_viscosity(state,f)
 budget=1e-5 if precision=='float32' else 1e-10
 torch.testing.assert_close(comp[0],geometric[0],rtol=budget,atol=budget)
 assert bool(torch.isfinite(comp).all())
 assert float(comp[0].abs().max())<1000  # recorded unguarded value: 20,257



@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("bc", ["freeSlip", "noSlip"])
def test_fixed_disc_morris_mirror_force(device, precision, bc):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from warpSPHBoundaries.fluxbridge import Geometry
    from warpSPHBoundaries.validation.disc_morris import morris_scalar

    wp.init()
    state, config, scheme = fixture(device, precision, "morris", "mirror", bc)
    scheme.fluxbridgeProjection = False
    radius = .25
    state.positions = state.positions.new_tensor([[.225, .15], [0., .25], [.5, 0.]])
    state.supports.fill_(.0625)
    scheme.fluxbridgeDomain = Geometry.discs(
        wp.from_torch(state.positions.new_zeros((1, 2))),
        wp.from_torch(state.positions.new_full((1,), radius)))
    scheme.fluxbridgePairCapacity = len(state.positions)
    wall = resolveFluxBridgeWall(state, config, scheme)
    wall.batch.check()
    wall.viscosity(state, False)
    budget = 1.e-5 if precision == "float32" else 1.e-10
    for _ in range(2):
        with ResidentExecution(device, allocations=True, precision=precision):
            acceleration = wall.viscosity(state, False)
        expected = []
        for q, h, v in zip(state.positions.cpu().tolist(), state.supports.cpu().tolist(),
                           state.velocities.cpu().tolist()):
            normal = q / np.linalg.norm(q)
            reflected = np.dot(v, normal) * normal if bc == "freeSlip" else np.array(v)
            integral = morris_scalar([0., 0.], radius, q, h, 192)
            expected.append(4 * scheme.diffusionParams.viscidNu * scheme.analyticWallMass * integral * reflected)
        torch.testing.assert_close(acceleration, acceleration.new_tensor(np.stack(expected)), rtol=budget, atol=budget)
        assert torch.all((acceleration * state.velocities).sum(1) <= 0)
        state.velocities.neg_()
