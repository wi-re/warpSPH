from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindBoundaryActions
"""Independent translated-image force/torque checks; no runtime oracle dependency."""
from types import SimpleNamespace
import os
import numpy as np
import pytest
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,DeviceAdjacency,Evaluator,Request
from test_direct_constant_consumers import scaled
from chain_reference import boundary_oracle
from chain_search import block

DEVICE=os.environ.get('FLUXBRIDGE_TEST_DEVICE','cpu')


def case(precision,kernel,reverse):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    def array(x,dtype=real):return wp.array(np.asarray(x),dtype=dtype,device=DEVICE)
    # Spanning source tile, both windings, empty query, mixed periodic flags.
    v=np.asarray([[[-.2,.0],[.8,.0],[-.2,.24]],[[.8,.0],[.8,.24],[-.2,.24]]],dtype=precision)
    v[1]=v[1,::-1]
    q=np.asarray([[.95,.3],[.04,.32],[.52,.29],[.3,2.]],dtype=precision);h=np.full(4,.43,dtype=precision)
    domain=SimpleNamespace(dim=2,min=array([0,0]),max=array([1,3]),periodic=array([True,False],bool))
    slots=makeHashMapSlots(len(q),domain,array([.43]),device=DEVICE)
    grid=slots.update_device(array(q),array(h));g=Geometry(array(v),2)
    search=DeviceSearch(g,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                        periodic=slots.periodicT,image_capacity=32,cell_capacity=2048,device=DEVICE)
    adj=DeviceAdjacency(search,len(q),64,build_reverse=reverse)
    adj.update(array(np.pad(q,((0,0),(0,1))),vec),array(h));adj.check()
    batch=bindBoundaryActions(Evaluator(g,[Request((0,0))],kernel=kernel,precision=precision,device=DEVICE,search=search).bind_device(adj))
    owners=array([0,0],int);center=np.asarray([[.3,.12]],dtype=precision);centers=array(center)
    pressure=np.asarray([.3,-.1,.04,.1],dtype=precision);sign=np.asarray([1,-1,1,1],dtype=precision)
    rho=np.asarray([1.1,.9,1.05,1.],dtype=precision);mass=np.asarray([.7,.4,.6,.2],dtype=precision)
    hydro=np.asarray([[[-.2,-.7],[.1,-.8],[-.2,-.3],[0,-.5]]],dtype=precision)
    velocity=np.asarray([[.4,-.3],[-.2,.5],[.1,-.2],[0,0]],dtype=precision)
    ub=np.asarray([[.02,.04],[.02,.04]],dtype=precision);mu=np.full(4,.03,dtype=precision)
    force=wp.empty((4,2),dtype=real,device=DEVICE);reactions=wp.empty((2,2),dtype=real,device=DEVICE)
    loads=wp.empty((1,3),dtype=real,device=DEVICE);status=wp.zeros(1,dtype=int,device=DEVICE)
    return SimpleNamespace(**locals())


def image_reference(d,order):
    power={'w2':4,'w4':6,'w6':8}[d.kernel];rows=[]
    for qi,q in enumerate(d.q.astype(float)):
        for e,v in enumerate(d.v.astype(float)):
            for tile in (-1,0,1):
                shift=np.array([tile,0.]);z=boundary_oracle(tuple(v.ravel()),tuple(q-shift),float(d.h[qi]),power,order)
                rows.append((qi,e,shift,z))
    return rows


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('reverse',[False,True])
def test_periodic_pressure_and_viscous_source_tile_loads(precision,kernel,reverse,monkeypatch):
    d=case(precision,kernel,reverse);budget=1e-5 if precision=='float32' else 1e-10;packing=.87
    def pressure():
        d.batch.pressure(d.array(d.pressure),d.array(d.sign),d.array(d.rho),d.array(d.mass),d.array(d.hydro),d.owners,d.centers,
                        force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status,packing=packing)
    # Bind actual live inputs outside the resident-call block.
    P,S,Rho,Mass,Hydro=map(d.array,(d.pressure,d.sign,d.rho,d.mass,d.hydro))
    def pressure():d.batch.pressure(P,S,Rho,Mass,Hydro,d.owners,d.centers,force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status,packing=packing)
    rows=image_reference(d,160);coarse=image_reference(d,112)
    scaled(np.asarray([z for *_,z in rows]),np.asarray([z for *_,z in coarse]),budget/4)
    expected=[]
    for viscous in (False,True):
        f=np.zeros((4,2));r=np.zeros((2,2));b=np.zeros((1,3))
        for qi in range(4):
            G=packing*sum((z[1:3] for i,e,s,z in rows if i==qi),start=np.zeros(2))
            A=packing*sum((d.hydro[0,qi].astype(float)@z[8:12].reshape(2,2) for i,e,s,z in rows if i==qi),start=np.zeros(2))
            pp=max(float(d.pressure[qi]),0);ratio=A@G/max(G@G,(1e-5*packing/float(d.h[qi]))**2)
            factor=pp+float(d.sign[qi])*float(d.pressure[qi])-(min(ratio+pp,0) if ratio<0 else 0)
            for i,e,s,z in rows:
                if i!=qi:continue
                reaction=float(d.mass[qi])*packing/float(d.rho[qi])*(factor*z[1:3]+d.hydro[0,qi].astype(float)@z[8:12].reshape(2,2))
                if viscous:reaction=2*float(d.mass[qi])*float(d.mu[qi])*packing/float(d.rho[qi])*(z[3]+z[5])*(d.velocity[qi].astype(float)-d.ub[e].astype(float))
                r[e]+=reaction;f[qi]-=reaction;b[0,:2]+=reaction
                lever=d.q[qi].astype(float)-s-d.center[0].astype(float)
                b[0,2]+=lever[0]*reaction[1]-lever[1]*reaction[0]
        expected.append((f,r,b))
    pressure()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True);pressure()
    assert d.status.numpy()[0]==0
    for a,e in zip((d.force,d.reactions,d.loads),expected[0]):scaled(a.numpy(),e,budget)
    Velocity,Ub,Mu=map(d.array,(d.velocity,d.ub,d.mu));normals=d.array(np.tile([0,1],(1,4,1)));slip=d.array([False],bool)
    def viscosity():d.batch.mirror_viscosity(Velocity,Ub,Rho,Mass,Mu,d.owners,d.centers,normals,slip,force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status,packing=packing)
    viscosity()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True);viscosity()
    assert d.status.numpy()[0]==0
    for a,e in zip((d.force,d.reactions,d.loads),expected[1]):scaled(a.numpy(),e,budget)
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:viscosity()
        wp.capture_launch(capture.graph)
        for a,e in zip((d.force,d.reactions,d.loads),expected[1]):scaled(a.numpy(),e,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
def test_periodic_combined_rhs_matches_separate_live_actions(precision):
    d=case(precision,'w6',True);budget=1e-5 if precision=='float32' else 1e-10
    P,Rho,Mass,Velocity,Ub,Mu=map(d.array,(d.pressure,d.rho,d.mass,d.velocity,d.ub,d.mu))
    gravity=d.array([[0,-.7]]*4);body_acceleration=d.array([[.1,.03]]);rho0=1.2
    hydro=d.array(rho0*(gravity.numpy()[None]-body_acceleration.numpy()[:,None]))
    surface=d.array([0,0,0,0],int);kinds=d.array([0,0,0,0],int);S=d.array(np.where(d.pressure<0,-1,1))
    normals=d.array(np.tile([0,1],(1,4,1)));slip=d.array([False],bool)
    d.batch.pressure(P,S,Rho,Mass,hydro,d.owners,d.centers,force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status)
    pf,pr,pb=[a.numpy().copy() for a in (d.force,d.reactions,d.loads)]
    d.batch.mirror_viscosity(Velocity,Ub,Rho,Mass,Mu,d.owners,d.centers,normals,slip,
                             force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status)
    vf,vr,vb=[a.numpy().copy() for a in (d.force,d.reactions,d.loads)]
    rate=wp.empty(4,dtype=d.real,device=DEVICE)
    d.batch.continuity(Velocity,Ub,Rho,out=rate,status=d.status);expected_rate=rate.numpy().copy()
    acceleration=wp.empty_like(d.force);density_rate=wp.empty_like(rate);viscous_reactions=wp.empty_like(d.reactions);viscous_loads=wp.empty_like(d.loads)
    fluid_a=d.array([[.03,-.01]]*4);fluid_r=d.array([.02]*4)
    d.batch.delta_sph_rhs(P,surface,kinds,Rho,Mass,gravity,body_acceleration,Velocity,Ub,Mu,d.owners,d.centers,normals,slip,fluid_a,fluid_r,
        acceleration=acceleration,density_rate=density_rate,pressure_reactions=d.reactions,pressure_loads=d.loads,
        viscous_reactions=viscous_reactions,viscous_loads=viscous_loads,status=d.status,rest_density=rho0)
    assert d.status.numpy()[0]==0
    for a,e in ((acceleration,fluid_a.numpy()+(pf+vf)/d.mass[:,None]),(density_rate,fluid_r.numpy()+expected_rate),
                (d.reactions,pr),(d.loads,pb),(viscous_reactions,vr),(viscous_loads,vb)):scaled(a.numpy(),e,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
def test_periodic_loads_follow_query_wrap_and_source_tile_translation(precision):
    d=case(precision,'w6',True);budget=1e-5 if precision=='float32' else 1e-10
    P,S,Rho,Mass,Hydro=map(d.array,(d.pressure,d.sign,d.rho,d.mass,d.hydro))
    def apply():d.batch.pressure(P,S,Rho,Mass,Hydro,d.owners,d.centers,force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status)
    apply();expected=[a.numpy().copy() for a in (d.force,d.reactions,d.loads)]
    outside=d.q.copy();outside[:,0]+=2.
    x=d.array(np.pad(outside,((0,0),(0,1))),d.vec);h=d.array(d.h)
    d.slots.update_device(d.array(outside),h);d.adj.update(x,h);apply()
    assert d.status.numpy()[0]==0
    for a,e in zip((d.force,d.reactions,d.loads),expected):scaled(a.numpy(),e,budget)
    translated=d.v.copy();translated[:,:,0]+=1.
    d.g.update_device(d.array(translated));d.centers.assign(d.center+[[1.,0.]])
    d.search.rebuild_device();d.adj.update(x,h);apply()
    assert d.status.numpy()[0]==0
    for a,e in zip((d.force,d.reactions,d.loads),expected):scaled(a.numpy(),e,budget)
