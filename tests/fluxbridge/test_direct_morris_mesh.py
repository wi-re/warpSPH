from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindBoundaryActions
"""Physical mesh/rotation closure, independently integrated from original inputs."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,DeviceAdjacency,DeviceSearch
from test_direct_morris import case,DEVICE
from chain_reference import mesh_oracle
from chain_reference import boundary_oracle
from test_direct_constant_consumers import scaled
from chain_search import search_for,block


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('periodic',[False,True])
def test_rotating_complement_live_inputs_and_loads(precision,kernel,periodic,monkeypatch):
    d=case(precision,kernel,periodic);omega=d.array([.7]);spin=float(omega.numpy()[0]);centers=d.args[15].numpy().astype(float)
    lever=d.q.astype(float)-centers[0]
    if periodic:lever[:,0]-=d.period*np.round(lever[:,0]/d.period)
    v=np.asarray(d.velocity+spin*np.stack((-lever[:,1],lever[:,0]),axis=-1),dtype=precision);d.args[0].assign(v)
    acc=np.zeros((d.n,2));expected=np.zeros_like(acc)
    for i in range(d.n):
        delta=d.q.astype(float)-d.q[i].astype(float)
        if periodic:delta[:,0]-=d.period*np.round(delta[:,0]/d.period)
        weight=d.mass.astype(float)*d.K(np.linalg.norm(delta,axis=1));acc[i]=2*d.nu*np.sum(weight[:,None]*(v[i].astype(float)-v.astype(float)),axis=0)
        if i not in d.selected:continue
        dist=float(d.distance[i]);s=dist+delta@d.normal[i];T0=-weight.sum();T1=-np.sum(weight*s);T2=-d.calibration-np.sum(weight*s*s)
        G=T1/dist-T0;H=.5*(T2-dist*T1);M1=-np.sum(weight[:,None]*delta,axis=0);rot=2*d.nu*spin*np.array([-M1[1],M1[0]])
        relative=v[i].astype(float)-d.body_velocity[0].astype(float)-spin*np.array([-lever[i,1],lever[i,0]])
        L=((acc[i]-rot)/(d.nu*d.calibration)-2/d.calibration*G*relative)/(1+2/d.calibration*H)
        expected[i]=d.mass[i]*(-2*d.nu*(G*relative+H*L)-rot)
    d.args[6].assign(np.asarray(acc,dtype=precision))
    def apply():return d.batch.morris_no_slip(*d.args,angular_velocity=omega,force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status,rest_density=1.)
    apply();assert d.status.numpy()[0]==0
    budget=1e-5 if precision=='float32' else 1e-10
    scaled(d.force.numpy(),expected,budget)
    scaled(d.force.numpy().sum(0)+d.reactions.numpy().sum(0),np.zeros(2),budget)
    scaled(d.loads.numpy()[0,:2],d.reactions.numpy().sum(0),budget)
    with monkeypatch.context() as patch:block(patch,wp.get_device(DEVICE),True);apply()
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:apply()
        omega.fill_(-.2);wp.capture_launch(capture.graph);changed=d.force.numpy().copy();apply();scaled(d.force.numpy(),changed,budget)
    omega.fill_(float('nan'));apply();assert d.status.numpy()[0]!=0
    for a in (d.force,d.reactions,d.loads):assert np.isnan(a.numpy()).all()
    omega.fill_(spin);apply();assert d.status.numpy()[0]==0


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('target',[None,.945,.98])
@pytest.mark.parametrize('scale',[1.,.01])
def test_curved_triangle_mesh_rotating_forces_elements_and_torque(precision,kernel,target,scale,monkeypatch):
    # A faceted curved solid. One point is near a face; another is near a corner.
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    def array(x,dtype=real):return wp.array(np.asarray(x),dtype=dtype,device=DEVICE)
    angles=np.linspace(0,2*np.pi,9)[:-1]+.2;polygon=np.stack((.3*np.cos(angles),.3*np.sin(angles)),axis=-1)
    polygon*=scale
    vertices=np.asarray([[ [0,0],polygon[j],polygon[(j+1)%8]] for j in range(8)],dtype=precision)
    vertices[1::2]=vertices[1::2,::-1]
    q=np.asarray(np.array([[.02,.35],[.28,.25],[-.1,.43],[1.5,1.5]])*scale,dtype=precision);h=np.full(4,.6*scale,dtype=precision);n=4
    geo=Geometry(array(vertices),2);search,grid=search_for(geo,q,h);adj=DeviceAdjacency(search,n,n*8)
    adj.update(array(np.pad(q,((0,0),(0,1))),vec),array(h));adj.check()
    batch=bindBoundaryActions(Evaluator(geo,[Request((0,0))],kernel=kernel,precision=precision,device=DEVICE,search=search).bind_device(adj))
    distances=[];normals=[]
    for x in q:
        nearest=None
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            edge=b-a;t=np.clip((x-a)@edge/(edge@edge),0,1);y=a+t*edge;d=np.linalg.norm(x-y)
            if nearest is None or d<nearest[0]:nearest=(d,(x-y)/d)
        distances.append(nearest[0]);normals.append(nearest[1])
    normals=np.asarray(np.asarray(normals)*1.000002,dtype=precision);distances=np.asarray(distances,dtype=precision)
    U=np.asarray([[.12,-.06]],dtype=precision);omega=array([.7]);spin=float(omega.numpy()[0]);rho=np.asarray([1.1,.93,1.05,1.],dtype=precision)
    mass=np.full(n,.012*scale*scale,dtype=precision);velocity=np.asarray(U[0]+spin*np.stack((-q[:,1],q[:,0]),axis=-1)+q@np.array([[.3,.4],[-.2,.1]]),dtype=precision)
    power={'w2':4,'w4':6,'w6':8}[kernel];norm={4:7/np.pi,6:9/np.pi,8:78/(7*np.pi)}[power];nu=.03;cal=.7
    fields=[];overlaps=[]
    for i in range(n):
        fields.append(sum((mesh_oracle(v,q[i],float(h[i]),normals[i],power,320) for v in vertices),start=np.zeros(3))*norm)
        overlaps.append([boundary_oracle(tuple(v.astype(float).ravel()),tuple(q[i].astype(float)),float(h[i]),power,192)[0] for v in vertices])
    overlaps=np.asarray(overlaps);fields=np.asarray(fields)
    r=np.linalg.norm(q.astype(float)[None]-q.astype(float)[:,None],axis=-1)/h[:,None]
    Q={4:-20*np.ones_like(r),6:-56/3*(1+5*r),8:-22*(1+7*r+16*r*r)}[power]
    K=norm*np.maximum(1-r,0)**(power-1)*r*r*Q/(h[:,None]**4*(r*r+.0025))
    radial={4:[1,4,0,0],6:[1,6,35/3,0],8:[1,8,25,32]}[power]
    W=norm*np.maximum(1-r,0)**power*np.polynomial.polynomial.polyval(r,radial)/h[:,None]**2
    if target is not None:mass*=np.asarray((target-overlaps[0].sum())/np.sum(mass/rho*W[0]),dtype=precision)
    fluid=np.zeros((n,2));expected=np.zeros((n,2));reaction=np.zeros((8,2));body=np.zeros((1,3))
    for i in range(3):
        delta=q.astype(float)-q[i].astype(float);w=mass/rho*(rho[i]+rho)/(2*rho[i])*K[i];s=distances[i]+delta@normals[i]
        fluid[i]=2*nu*np.sum(w[:,None]*(velocity[i].astype(float)-velocity.astype(float)),axis=0)
        T0=-sum(w);T1=-sum(w*s);T2=-cal-sum(w*s*s);first=-np.sum(w[:,None]*delta,axis=0)
        c=np.clip((overlaps[i].sum()+np.sum(mass/rho*W[i])-.92)/.05,0,1)
        M=fields[i];first=c*first+(1-c)*M[:2]
        G=c*(T1/distances[i]-T0)+(1-c)*(M[:2]@normals[i])/distances[i]
        H=c*.5*(T2-distances[i]*T1)+(1-c)*.5*(M[2]+distances[i]*(M[:2]@normals[i]))
        beta=2*nu/rho[i];b=beta/(nu*cal);rot=beta*spin*np.array([-first[1],first[0]])
        relative=velocity[i].astype(float)-U[0].astype(float)-spin*np.array([-q[i,1],q[i,0]])
        L=((fluid[i]-rot)/(nu*cal)-b*G*relative)/(1+b*H);acc=-beta*(G*relative+H*L)-rot
        expected[i]=mass[i]*acc
        for e,w in enumerate(overlaps[i]):
            f=-expected[i]*w/overlaps[i].sum();reaction[e]+=f;body[0,:2]+=f;body[0,2]+=q[i,0]*f[1]-q[i,1]*f[0]
    args=[array(velocity),array(U),array(rho),array(mass),array([nu]),array([cal]),array(fluid),array([0]*n,int),array(np.arange(0,n*n+1,n),int),array(np.tile(np.arange(n),n),int),array([0,0,0,-1],int),array(distances),array([.05*scale]),array(normals),array([0]*8,int),array([[0,0]])]
    force=wp.empty((n,2),dtype=real,device=DEVICE);reactions=wp.empty((8,2),dtype=real,device=DEVICE);loads=wp.empty((1,3),dtype=real,device=DEVICE);status=wp.zeros(1,dtype=int,device=DEVICE)
    def apply():batch.morris_no_slip(*args,angular_velocity=omega,force=force,reactions=reactions,body_loads=loads,status=status,rest_density=1.)
    apply();assert status.numpy()[0]==0;budget=1e-5 if precision=='float32' else 1e-10
    for a,e in ((force,expected),(reactions,reaction),(loads,body)):scaled(a.numpy(),e,budget)
    with monkeypatch.context() as patch:block(patch,wp.get_device(DEVICE),True);apply()
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:apply()
        wp.capture_launch(capture.graph)
        for a,e in ((force,expected),(reactions,reaction),(loads,body)):scaled(a.numpy(),e,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('periodic',[False,True])
@pytest.mark.parametrize('reverse',[False,True])
def test_load_partition_with_two_bodies_and_live_final_forces(precision,periodic,reverse):
    # Isolate assembly: distribute the requested particle force using an
    # independent area integral, including different source-tile image levers.
    d=case(precision,'w6',periodic);real=getattr(wp,precision)
    d.args[1]=d.array([[.13,-.07],[-.04,.09]])
    d.args[14]=d.array([0,1],int);d.args[15]=d.array([[0,-.5],[.2,-.3]])
    contact=np.full(d.n,-1,dtype=int);contact[d.selected]=[0,1,0];d.args[10]=d.array(contact,int)
    omega=d.array([.7,-.2]);adj=DeviceAdjacency(d.search,d.n,d.n*2,build_reverse=reverse)
    adj.update(d.adj.positions,d.adj.supports);adj.check();batch=bindBoundaryActions(d.batch.evaluator.bind_device(adj))
    loads=wp.empty((2,3),dtype=real,device=DEVICE)
    def apply():batch.morris_no_slip(*d.args,angular_velocity=omega,force=d.force,reactions=d.reactions,body_loads=loads,status=d.status,rest_density=1.)
    def check():
        assert d.status.numpy()[0]==0
        force=d.force.numpy().astype(float);expected=np.zeros((2,2));body=np.zeros((2,3));centers=d.args[15].numpy().astype(float)
        for i in d.selected:
            b=contact[i];terms=[]
            for tile in ((-1,0,1) if periodic else (0,)):
                shift=np.array([tile*d.period,0.]);w=boundary_oracle(tuple(d.v[b].astype(float).ravel()),tuple(d.q[i].astype(float)-shift),float(d.h[i]),8,192)[0]
                terms.append((shift,w))
            weight=sum(w for _,w in terms)
            for shift,w in terms:
                reaction=-force[i]*w/weight;expected[b]+=reaction;body[b,:2]+=reaction
                lever=d.q[i].astype(float)-shift-centers[b];body[b,2]+=lever[0]*reaction[1]-lever[1]*reaction[0]
        budget=1e-5 if precision=='float32' else 1e-10
        scaled(d.reactions.numpy(),expected,budget);scaled(loads.numpy(),body,budget)
        return force
    apply();first=check()
    # In particular, the physical output cannot act as a cache across actions.
    d.args[0].assign(np.asarray(d.velocity+np.array([.17,-.08]),dtype=precision));apply();second=check()
    assert np.max(np.abs(first-second))>1e-6


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('count',[32,33,8193])
def test_short_long_rows_and_concentrated_original_mass_loads(precision,count):
    # Exercise both sides of the CUDA short-row boundary and concentrated
    # final-output sums. Mass is unchanged when additional particles are added.
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    def array(x,dtype=real):return wp.array(np.asarray(x),dtype=dtype,device=DEVICE)
    vertices=np.asarray([[[-2,-1],[2,-1],[-2,0]],[[2,-1],[2,0],[-2,0]]],dtype=precision)
    q=np.tile(np.asarray([[0,.05]],dtype=precision),(count,1));h=np.full(count,.4,dtype=precision)
    geometry=Geometry(array(vertices),2);search,grid=search_for(geometry,q,h)
    adj=DeviceAdjacency(search,count,2*count,build_reverse=True)
    adj.update(array(np.pad(q,((0,0),(0,1))),vec),array(h));assert adj.check()==2*count
    np.testing.assert_array_equal(np.diff(adj.reverse_offsets.numpy()),[count,count])
    batch=bindBoundaryActions(Evaluator(geometry,[Request((0,0))],kernel='w6',precision=precision,device=DEVICE,search=search).bind_device(adj))
    velocity=np.resize(np.asarray([[.4,-.2],[-.3,.6],[.1,.2]],dtype=precision),(count,2))
    mass=np.full(count,.01,dtype=precision);nu=float(np.asarray(.03,dtype=precision));cal=float(np.asarray(.7,dtype=precision))
    force=wp.empty((count,2),dtype=real,device=DEVICE);reactions=wp.empty((2,2),dtype=real,device=DEVICE);loads=wp.empty((1,3),dtype=real,device=DEVICE);status=wp.zeros(1,dtype=int,device=DEVICE)
    args=[array(velocity),array([[0,0]]),array(np.ones(count)),array(mass),array([nu]),array([cal]),array(np.zeros((count,2))),array(np.zeros(count),int),
          array(np.arange(count+1),int),array(np.arange(count),int),array(np.zeros(count),int),array(q[:,1]),array([.1]),array(np.tile([0,1],(count,1))),array([0,0],int),array([[0,-.5]])]
    batch.morris_no_slip(*args,force=force,reactions=reactions,body_loads=loads,status=status,rest_density=1.)
    assert status.numpy()[0]==0
    norm=78/(7*np.pi);M=sum((mesh_oracle(v,q[0],float(h[0]),[0,1],8,256) for v in vertices),start=np.zeros(3))*norm
    overlap=np.asarray([boundary_oracle(tuple(v.astype(float).ravel()),tuple(q[0].astype(float)),float(h[0]),8,192)[0] for v in vertices])
    assert overlap.sum()+mass[0]*norm/float(h[0])**2<.92
    d=float(q[0,1]);G=M[1]/d;H=.5*(M[2]+d*M[1]);a=-2*nu*G/(1+2*H/cal)
    expected=mass.astype(float)[:,None]*a*velocity.astype(float);total=-expected.sum(0)
    reaction=overlap[:,None]/overlap.sum()*total
    lever=q[0].astype(float)-[0,-.5];body=np.array([[*total,lever[0]*total[1]-lever[1]*total[0]]])
    budget=1e-5 if precision=='float32' else 1e-10
    for out,truth in ((force,expected),(reactions,reaction),(loads,body)):scaled(out.numpy(),truth,budget)
