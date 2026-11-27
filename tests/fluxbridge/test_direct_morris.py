from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindBoundaryActions
"""Manufactured linear/quadratic no-slip fields on actual fluid neighborhoods."""
from types import SimpleNamespace
import os
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,DeviceAdjacency,DeviceSearch
from chain_search import search_for,block
from test_direct_constant_consumers import scaled
from chain_reference import boundary_oracle

DEVICE=os.environ.get('FLUXBRIDGE_TEST_DEVICE','cpu')


def case(precision,kernel,periodic=False,scale=1.,angle=0.):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    def array(x,dtype=real):return wp.array(np.asarray(x),dtype=dtype,device=DEVICE)
    dx=.1*scale;nu=.03
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    q=np.asarray([(x,y) for y in np.arange(.05,1.2,.1) for x in np.arange(-1,1.01,.1)],dtype=precision);n=len(q)
    if scale!=1. or angle!=0.:q=np.asarray((q*scale)@rotation.T,dtype=precision)
    h=np.full(n,.4*scale,dtype=precision);mass=np.full(n,dx*dx,dtype=precision);rho=np.ones(n,dtype=precision)
    v=np.asarray([[[-2,-1],[2,-1],[-2,0]],[[2,-1],[2,0],[-2,0]]],dtype=precision)
    if periodic:v[:,:,0]*=np.asarray(1.05/2.,dtype=precision)
    if scale!=1. or angle!=0.:v=np.asarray((v*scale)@rotation.T,dtype=precision)
    geometry=Geometry(array(v),2)
    period=float(np.asarray(1.05,dtype=precision)-np.asarray(-1.05,dtype=precision))
    if periodic:
        from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
        domain=SimpleNamespace(dim=2,min=array([-1.05,-1]),max=array([1.05,2]),periodic=array([True,False],bool))
        slots=makeHashMapSlots(n,domain,array([.4]),device=DEVICE);grid=slots.update_device(array(q),array(h))
        search=DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                            periodic=slots.periodicT,image_capacity=16,cell_capacity=2048,device=DEVICE)
    else:search,grid=search_for(geometry,q,h)
    adj=DeviceAdjacency(search,n,n*2);adj.update(array(np.pad(q,((0,0),(0,1))),vec),array(h));adj.check()
    batch=bindBoundaryActions(Evaluator(geometry,[Request((0,0))],kernel=kernel,precision=precision,device=DEVICE,search=search).bind_device(adj))
    contact=np.full(n,-1,dtype=int);selected=np.array([0,21,42] if periodic else [10,31,52]);contact[selected]=0
    normal=np.tile(rotation[:,1],(n,1)).astype(precision);distance=np.asarray(q@rotation[:,1],dtype=precision);spacing=np.full(n,dx,dtype=precision)
    body_velocity=np.array([[.13,-.07]],dtype=precision);slope=np.array([.4,-.3]);lap=np.array([.7,.2])
    velocity=np.asarray(body_velocity[0]+distance[:,None]*slope+.5*distance[:,None]**2*lap,dtype=precision)
    offsets=[0];neighbors=[];fluid_acc=np.zeros((n,2));power={'w2':4,'w4':6,'w6':8}[kernel]
    radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
    def K(r):
        support=.4*scale;z=np.maximum(1-r/support,0);r=r/support
        p=sum(c*r**j for j,c in enumerate(radial));dp=sum(j*c*r**(j-1) for j,c in enumerate(radial) if j)
        return norm*z**(power-1)*(z*dp-power*p)*r/(support**4*(r*r+.0025))
    for i in range(n):
        delta=q.astype(float)-q[i].astype(float)
        if periodic:delta[:,0]-=period*np.round(delta[:,0]/period)
        r=np.linalg.norm(delta,axis=1);ids=np.where(r<float(h[i]))[0]
        neighbors.extend(ids);offsets.append(len(neighbors))
        weight=mass.astype(float)*K(r)
        fluid_acc[i]=2*nu*np.sum(weight[:,None]*(velocity[i].astype(float)-velocity.astype(float)),axis=0)
    # Calibration from a complete infinite lattice truncated at the same support.
    lattice=np.array([(i*dx,j*dx) for i in range(-4,5) for j in range(-4,5)])
    calibration=-np.sum(dx*dx*K(np.linalg.norm(lattice,axis=1))*lattice[:,1]**2)
    force=wp.empty((n,2),dtype=real,device=DEVICE);reactions=wp.empty((2,2),dtype=real,device=DEVICE);loads=wp.empty((1,3),dtype=real,device=DEVICE)
    status=wp.zeros(1,dtype=int,device=DEVICE)
    args=[array(velocity),array(body_velocity),array(rho),array(mass),array(np.full(n,nu)),array(np.full(n,calibration)),array(fluid_acc),array(np.zeros(n),int),
          array(offsets,int),array(neighbors,int),array(contact,int),array(distance),array(spacing),array(normal),array([0,0],int),array(np.array([[0,-.5*scale]])@rotation.T)]
    def apply():return batch.morris_no_slip(*args,force=force,reactions=reactions,body_loads=loads,status=status,rest_density=1.)
    return SimpleNamespace(**locals())


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('periodic',[False,True])
def test_live_morris_quadratic_balance_and_loads(precision,kernel,periodic,monkeypatch):
    d=case(precision,kernel,periodic);budget=1e-5 if precision=='float32' else 1e-10
    d.apply();assert d.status.numpy()[0]==0
    # Independent scalar closure in original equations, not the runtime reduction.
    expected=np.zeros((d.n,2));reaction=np.zeros((2,2));body=np.zeros((1,3))
    for i in d.selected:
        delta=d.q.astype(float)-d.q[i].astype(float)
        if periodic:delta[:,0]-=d.period*np.round(delta[:,0]/d.period)
        r=np.linalg.norm(delta,axis=1);w=d.mass.astype(float)*d.K(r)
        s=d.distance[i].astype(float)+delta[:,1];T0=-w.sum();T1=-(w*s).sum();T2=-d.calibration-(w*s*s).sum()
        G=T1/float(d.distance[i])-T0;H=.5*(T2-float(d.distance[i])*T1);beta=2*d.nu;realized=d.nu*d.calibration
        relative=d.velocity[i].astype(float)-d.body_velocity[0].astype(float)
        L=(d.fluid_acc[i]/realized-beta/realized*G*relative)/(1+beta/realized*H)
        wall=-beta*(G*relative+H*L);expected[i]=float(d.mass[i])*wall
        images=[(e,np.array([tile*d.period,0.]),boundary_oracle(tuple(v.astype(float).ravel()),tuple(d.q[i].astype(float)-[tile*d.period,0]),float(d.h[i]),d.power,160)[0])
                for e,v in enumerate(d.v) for tile in ((-1,0,1) if periodic else (0,))]
        total=sum(z for _,_,z in images)
        for e,shift,z in images:
            element=-expected[i]*z/total;reaction[e]+=element;body[0,:2]+=element
            lever=d.q[i].astype(float)-shift-[0,-.5];body[0,2]+=lever[0]*element[1]-lever[1]*element[0]
        # Actual fluid sum plus closure reproduces the specified quadratic field.
        scaled(d.fluid_acc[i]+wall,d.nu*d.calibration*d.lap,2e-6 if precision=='float32' else 1e-10)
    for a,e in ((d.force,expected),(d.reactions,reaction),(d.loads,body)):scaled(a.numpy(),e,budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True);d.apply()
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:d.apply()
        wp.capture_launch(capture.graph)
        scaled(d.force.numpy(),expected,budget)
    # Changed live velocity and fluid term: a co-moving fluid has zero drag.
    d.args[0].assign(np.tile(d.body_velocity,(d.n,1)));d.args[6].zero_();d.apply()
    assert d.status.numpy()[0]==0
    for a in (d.force,d.reactions,d.loads):scaled(a.numpy(),np.zeros(a.shape),budget)


def test_morris_incomplete_support_invalid_csr_and_recovery():
    d=case('float64','w6');d.apply();assert d.status.numpy()[0]==0
    original=[a.numpy().copy() for a in (d.force,d.reactions,d.loads)]
    # Uniform solver properties stay as single resident scalars, without N copies.
    d.args[4]=d.array([d.nu]);d.args[5]=d.array([d.calibration]);d.args[12]=d.array([d.dx]);d.apply()
    assert d.status.numpy()[0]==0
    for a,e in zip((d.force,d.reactions,d.loads),original):np.testing.assert_array_equal(a.numpy(),e)
    # The caller's CSR may have unused capacity, including poisoned tail slots.
    d.args[9]=d.array(np.r_[d.args[9].numpy(),[-77]*19],int);d.apply()
    assert d.status.numpy()[0]==0
    for a,e in zip((d.force,d.reactions,d.loads),original):np.testing.assert_array_equal(a.numpy(),e)
    saved=d.args[8].numpy().copy();d.args[8].fill_(-1);d.apply();assert d.status.numpy()[0]!=0
    for a in (d.force,d.reactions,d.loads):assert np.isnan(a.numpy()).all()
    d.args[8].assign(saved);d.args[3].fill_(1e-5);d.apply()
    assert d.status.numpy()[0]==0
    for a in (d.force,d.reactions,d.loads):assert np.isfinite(a.numpy()).all()
    scaled(d.force.numpy().sum(axis=0)+d.reactions.numpy().sum(axis=0),np.zeros(2),1e-10)
    d.args[4].zero_();d.apply()
    assert d.status.numpy()[0]==0
    for a in (d.force,d.reactions,d.loads):np.testing.assert_array_equal(a.numpy(),0.)
    d.args[4].fill_(d.nu);d.args[3].zero_();d.apply()
    assert d.status.numpy()[0]==0
    for a in (d.force,d.reactions,d.loads):np.testing.assert_array_equal(a.numpy(),0.)
    d.args[3].assign(d.mass);d.apply();assert d.status.numpy()[0]==0
    # Preserve the existing solver's clamp on signed contact distances.
    d.args[11].fill_(-.1);d.apply();assert d.status.numpy()[0]==0
    clamped=[a.numpy().copy() for a in (d.force,d.reactions,d.loads)]
    d.args[11].fill_(.25*d.dx);d.apply();assert d.status.numpy()[0]==0
    for a,e in zip((d.force,d.reactions,d.loads),clamped):np.testing.assert_array_equal(a.numpy(),e)


def incomplete_expected(d,target=None):
    """A waterline at a flat wall; the old equations with independent integrals."""
    from chain_reference import flat_oracle
    i=int(d.selected[0]);contact=np.full(d.n,-1);contact[i]=0;d.args[10].assign(contact)
    delta=d.q.astype(float)-d.q[i].astype(float)
    if d.periodic:delta[:,0]-=d.period*np.round(delta[:,0]/d.period)
    # Remove the fluid on one side of the waterline. This leaves air above
    # part of the same wall rather than pretending all missing neighbors are solid.
    normal=d.args[13].numpy()[i].astype(float);tangent=np.array([normal[1],-normal[0]])
    kinds=np.where(delta@tangent>.025*d.scale,1,0);d.args[7].assign(kinds)
    r=np.linalg.norm(delta,axis=1);rn=r/float(d.h[i]);radial=np.polynomial.polynomial.polyval(rn,d.radial)
    W=d.norm*np.maximum(1-rn,0)**d.power*radial/float(d.h[i])**2
    images=[(e,np.array([tile*d.period,0.]),boundary_oracle(tuple(v.astype(float).ravel()),tuple(d.q[i].astype(float)-[tile*d.period,0]),float(d.h[i]),d.power,192)[0])
            for e,v in enumerate(d.v) for tile in ((-1,0,1) if d.periodic else (0,))]
    wall_cover=sum(w for _,_,w in images)
    mass=d.mass.astype(float).copy()
    if target is not None:
        mass*=(target-wall_cover)/np.sum(mass[kinds==0]*W[kinds==0])
    d.args[3].assign(mass.astype(d.precision));mass=d.args[3].numpy().astype(float)
    fluid=mass*d.K(r);fluid[kinds!=0]=0
    acc=np.zeros((d.n,2));acc[i]=2*d.nu*np.sum(fluid[:,None]*(d.velocity[i].astype(float)-d.velocity.astype(float)),axis=0)
    d.args[6].assign(acc.astype(d.precision));acc=d.args[6].numpy().astype(float)
    distance=float(d.args[11].numpy()[i]);s=distance+delta@normal
    T=np.array([-fluid.sum(),-np.sum(fluid*s),-d.calibration-np.sum(fluid*s*s)])
    coverage=wall_cover+np.sum(mass[kinds==0]*W[kinds==0]);blend=np.clip((coverage-.92)/.05,0,1)
    geom=flat_oracle(distance,float(d.h[i]),d.power,192);refined=flat_oracle(distance,float(d.h[i]),d.power,320)
    scaled(geom,refined,2e-12)
    T=blend*T+(1-blend)*refined
    G=T[1]/distance-T[0];H=.5*(T[2]-distance*T[1]);beta=2*d.nu;realized=d.nu*d.calibration
    relative=d.velocity[i].astype(float)-d.body_velocity[0].astype(float)
    L=(acc[i]/realized-beta/realized*G*relative)/(1+beta/realized*H)
    wall=-beta*(G*relative+H*L)
    expected=np.zeros((d.n,2));expected[i]=mass[i]*wall
    reactions=np.zeros((2,2));loads=np.zeros((1,3))
    for e,shift,w in images:
        reaction=-expected[i]*w/wall_cover;reactions[e]+=reaction;loads[0,:2]+=reaction
        lever=d.q[i].astype(float)-shift-d.args[15].numpy()[0].astype(float);loads[0,2]+=lever[0]*reaction[1]-lever[1]*reaction[0]
    return expected,reactions,loads,coverage,blend


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('periodic',[False,True])
@pytest.mark.parametrize('target',[None,.945,.98],ids=['waterline','blended','complete'])
@pytest.mark.parametrize('row',[0,2])
def test_morris_free_surface_forces_and_loads(precision,kernel,periodic,target,row,monkeypatch):
    d=case(precision,kernel,periodic);budget=1e-5 if precision=='float32' else 1e-10
    d.selected=d.selected[row:row+1]
    expected,reactions,loads,coverage,blend=incomplete_expected(d,target)
    if target is None:assert coverage<.92
    elif target==.945:assert 0<blend<1
    else:assert blend==1
    d.apply();assert d.status.numpy()[0]==0
    for a,e in ((d.force,expected),(d.reactions,reactions),(d.loads,loads)):scaled(a.numpy(),e,budget)
    scaled(d.force.numpy().sum(0)+d.reactions.numpy().sum(0),np.zeros(2),budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True);d.apply()
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:d.apply()
        wp.capture_launch(capture.graph)
        scaled(d.force.numpy(),expected,budget)
    # Replay the same callable/graph with live inputs crossing the branch.
    expected,reactions,loads,_,_=incomplete_expected(d,.98 if target is None else None)
    if wp.get_device(DEVICE).is_cuda:wp.capture_launch(capture.graph)
    else:d.apply()
    assert d.status.numpy()[0]==0
    for a,e in ((d.force,expected),(d.reactions,reactions),(d.loads,loads)):scaled(a.numpy(),e,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
def test_morris_free_surface_rotated_scaled_wall(precision,kernel):
    d=case(precision,kernel,scale=.01,angle=.57);budget=1e-5 if precision=='float32' else 1e-10
    d.selected=d.selected[2:3]
    expected,reactions,loads,_,blend=incomplete_expected(d,.945)
    assert 0<blend<1
    d.apply();assert d.status.numpy()[0]==0
    for a,e in ((d.force,expected),(d.reactions,reactions),(d.loads,loads)):scaled(a.numpy(),e,budget)
