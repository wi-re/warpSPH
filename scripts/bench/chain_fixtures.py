"""Explicit diagnostic fixtures/actions shared by consumer checks and survey.

Fixture upload, NumPy references and setup synchronization are diagnostics.
No simulation or library execution imports this module.
"""
from types import SimpleNamespace
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,DeviceAdjacency,Evaluator,Request
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindBoundaryActions
sys.path.insert(0,str(Path(__file__).parents[2]/'tests/fluxbridge'))
from test_direct_constant_consumers import construct
from chain_search import search_for

def fixture(precision,device,count,*,split_mass=False,kernel='w6'):
    kernel_name=kernel
    import test_direct_constant_consumers as source
    source.DEVICE=device
    d=construct(precision,kernel_name)
    count=max(3,3*(count//3));repeat=count//3
    q=np.tile(d.q,(repeat,1));h=np.tile(d.h,repeat)
    positions2=d.array(q);supports=d.array(h)
    domain=SimpleNamespace(dim=2,min=d.array([-2.,-2.]),max=d.array([5.,5.]),periodic=d.array([False,False],bool))
    slots=makeHashMapSlots(count,domain,d.array([.9]),device=device)
    grid=slots.update_device(positions2,supports)
    search=DeviceSearch(d.g,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,periodic=slots.periodicT,cell_capacity=3072,device=device)
    adj=DeviceAdjacency(search,count,count*3,build_reverse=False)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    positions=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device)
    start=perf_counter();adj.update(positions,supports);wp.synchronize_device(device)
    d.search_seconds=perf_counter()-start;d.adj=adj;d.grid=grid;d.count=count;d.slots=slots;d.positions2=positions2
    d.ev=Evaluator(d.g,[Request((0,0))],kernel=kernel_name,precision=precision,device=device,search=search)
    d.b=bindBoundaryActions(d.ev.bind_device(adj))
    for name,values in (('P',d.p),('S',d.s),('Rho',d.rho),('Mass',d.m),('Mu',d.mu)):
        setattr(d,name,d.array(np.tile(values,repeat)))
    d.Velocity=d.array(np.tile(d.velocity,(repeat,1)))
    d.Hydro=d.array(np.tile(d.hydro,(1,repeat,1)));d.Normals=d.array(np.tile(d.normals,(1,repeat,1)))
    d.force=wp.empty((count,2),dtype=d.real,device=device)
    if split_mass:
        d.m=d.m/np.array(repeat,dtype=precision)
        d.Mass.assign(np.tile(d.m,repeat))
    return d

def distributed_fixture(precision,device,cells,kernel):
    d=curved_fixture(precision,device,cells,kernel)
    d.g=d.geo;d.b=d.batch;d.ev=d.batch.evaluator;d.count=d.n;d.search_seconds=None
    d.P=d.array(np.full(d.n,.1));d.S=d.array(np.ones(d.n));d.Rho=d.rho;d.Mass=d.mass
    d.Velocity=d.velocity;d.Ub=d.array(np.zeros((d.e,2)));d.Mu=d.array(np.full(d.n,.03))
    d.Owners=d.owners;d.Centers=d.centers;d.body_loads=d.loads
    d.Hydro=d.array(np.tile([.1,-.7],(1,d.n,1)));d.Normals=d.array(np.tile([0,1],(1,d.n,1)));d.Slip=d.array([False],bool)
    d.Fields=d.array(np.resize(np.array([[1.,.4],[-.3,.7],[.8,-.2]]),(d.e,2)))
    return d

def action(d,operator):
    dev=d.g.device;empty=lambda shape:wp.empty(shape,dtype=d.real,device=dev)
    n=d.count;b=d.b;status=d.status;packing=.87
    if operator in ('interpolation_gradient','interpolation_hessian','kernel_sum_jet'):
        derivatives={'interpolation_gradient':[(0,),(1,)],'interpolation_hessian':[(0,0),(0,1),(1,1)],
                     'kernel_sum_jet':[(),(0,),(1,),(0,0),(0,1),(1,1)]}[operator]
        b=Evaluator(d.g,[Request((0,0),derivative) for derivative in derivatives],kernel=d.kernel,precision=d.precision,device=dev,search=d.ev.device_search).bind_device(d.adj)
        if operator=='kernel_sum_jet':
            out=empty((n,len(derivatives)));return lambda:b.launch(out=out,status=status),(out,),True
        out=empty((n,len(derivatives),2));return lambda:b.interpolate_device(d.Fields,out=out,status=status),(out,),True
    if operator in ('morris_no_slip_loads','morris_rotating_loads'):
        return morris_actions(d)[operator],(d.force,d.reactions,d.loads),True
    if operator=='interpolation':
        out=empty((n,1,2));return lambda:b.raw_batch.interpolate_device(d.Fields,out=out,status=status),(out,),True
    if operator=='kernel_sum':
        out=empty((n,1));return lambda:b.raw_batch.launch(out=out,status=status),(out,),True
    if operator=='density':
        out=empty(n);return lambda:b.density(d.Rho,rest_density=1.2,out=out,status=status,packing=packing),(out,),True
    if operator=='continuity':
        out=empty(n);return lambda:b.continuity(d.Velocity,d.Ub,d.Rho,out=out,status=status,packing=packing),(out,),True
    if operator=='pressure_loads':
        return lambda:b.pressure(d.P,d.S,d.Rho,d.Mass,d.Hydro,d.Owners,d.Centers,force=d.force,reactions=d.reactions,body_loads=d.body_loads,status=status,packing=packing),(d.force,d.reactions,d.body_loads),True
    if operator=='viscosity_loads':
        return lambda:b.mirror_viscosity(d.Velocity,d.Ub,d.Rho,d.Mass,d.Mu,d.Owners,d.Centers,d.Normals,d.Slip,force=d.force,reactions=d.reactions,body_loads=d.body_loads,status=status,packing=packing),(d.force,d.reactions,d.body_loads),True
    if operator=='renormalization':
        fluid=d.array(np.tile(np.eye(2,dtype=d.precision),(n,1,1)));inverse=empty((n,2,2));minimum=empty(n)
        return lambda:b.renormalize(fluid,inverse=inverse,minimum=minimum,status=status,packing=packing),(inverse,minimum),True
    if operator=='cover_axis':
        fluid=empty((n,2));fluid.fill_(.2);out=empty((n,2))
        return lambda:b.cover_axis(fluid,number_density=.8,out=out,status=status),(out,),True
    if operator=='detector':
        fluid=empty((n,2));fluid.fill_(.2);counts=empty(n);counts.fill_(.2);out=wp.empty(n,dtype=int,device=dev)
        return lambda:b.detect_surface(fluid,counts,counts,number_density=.8,half_angle=.7,out=out,status=status),(out,),True
    if operator=='tensile_shift':
        out=empty((n,2));return lambda:b.shift_raw(d.Rho,rest_density=1.2,out=out,status=status,packing=packing,tensile_coefficient=.2,mass=d.Mass),(out,),True
    if operator=='shift_raw':
        out=empty((n,2));return lambda:b.shift_raw(d.Rho,rest_density=1.2,out=out,status=status,packing=packing),(out,),True
    if operator=='concentration_gradient':
        out=empty((n,2));return lambda:b.concentration_gradient(d.Rho,rest_density=1.2,out=out,status=status,packing=packing,summation_density=True),(out,),True
    if operator=='sector_area_action':
        axes=empty((n,2));axes.fill_(1.);out=empty(n)
        return lambda:b.sector_area(axes,.7,out=out,status=status),(out,),True
    if operator=='direction_extreme_action':
        directions=empty((2,n,2));directions.fill_(1.);out=empty((2,n))
        return lambda:b.direction_extreme(d.Owners,directions,out=out,status=status),(out,),True
    if operator=='resistance_loads':
        from warpSPHBoundaries.fluxbridge import ResistanceMaterial
        D=d.array(np.tile([[[[2.,.1],[.1,1.5]]]],(d.g.element_count,1,1,1)))
        material=ResistanceMaterial(d.g,D,d.Ub.reshape((d.g.element_count,1,2)),resistance_degree=0,velocity_degree=0)
        owner=material.compile(kernel=d.kernel,precision=d.precision,device=dev,search=d.ev.device_search)
        batch=owner.prepare_device(d.adj.positions,d.adj.supports,pair_capacity=d.adj.element.shape[0])
        reaction=batch.reaction.reshape((d.g.element_count,2))
        def apply():
            batch.apply_device(d.Velocity,d.Mass)
            wp.copy(status,batch.action_status)
        return apply,(batch.force,reaction,batch.power),True
    if operator=='characteristic_velocity':
        bodies=d.Centers.shape[0];ub=d.array(np.resize([[.02,-.01],[.1,.04]],(bodies,2)));pinned=d.array(np.resize([False,True],bodies),bool);noslip=d.array(np.resize([True,False],bodies),bool);out=empty(n)
        return lambda:b.characteristic_velocity(d.Owners,d.Velocity,ub,pinned,noslip,out=out,status=status),(out,),True
    if operator=='delta_sph_rhs':
        surface=wp.zeros(n,dtype=int,device=dev);kinds=wp.zeros_like(surface);fa=wp.zeros((n,2),dtype=d.real,device=dev);fr=wp.zeros(n,dtype=d.real,device=dev)
        acceleration=empty((n,2));rate=empty(n);vr=empty((d.g.element_count,2));vb=empty((d.Centers.shape[0],3))
        gravity=d.array(np.resize([[.1,-.5],[.3,-.6],[0.,-.7]],(n,2)));body_acceleration=d.array(np.resize([[.2,.1],[-.1,.05]],(d.Centers.shape[0],2)))
        return lambda:b.delta_sph_rhs(d.P,surface,kinds,d.Rho,d.Mass,gravity,body_acceleration,d.Velocity,d.Ub,d.Mu,d.Owners,d.Centers,d.Normals,d.Slip,fa,fr,
            acceleration=acceleration,density_rate=rate,pressure_reactions=d.reactions,pressure_loads=d.body_loads,
            viscous_reactions=vr,viscous_loads=vb,status=status,packing=packing),(acceleration,rate,d.reactions,d.body_loads,vr,vb),True
    raise ValueError(operator)

def curved_fixture(precision,device,cells,kernel):
    """Distributed faceted solids, four original fluid neighbors per patch.

    This disconnected area mesh is one rigid body. It avoids a dense body/query
    scan per patch; no additional production index/storage is introduced.
    """
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    def array(x,dtype=real):return wp.array(np.asarray(x),dtype=dtype,device=device)
    cells=int(cells);width=max(1,int(np.ceil(np.sqrt(cells))));height=(cells+width-1)//width
    translation=2*np.stack((np.arange(cells)%width,np.arange(cells)//width),axis=-1)
    angles=np.arange(8)*np.pi/4+.2;polygon=.3*np.stack((np.cos(angles),np.sin(angles)),axis=-1)
    triangles=np.array([[[0,0],polygon[j],polygon[(j+1)%8]] for j in range(8)])
    local=np.array([[.02,.35],[.28,.25],[-.1,.43],[-.35,.1]])
    v=(triangles[None]+translation[:,None,None,:]).reshape(-1,3,2).astype(precision)
    q=(local[None]+translation[:,None,:]).reshape(-1,2).astype(precision);n=len(q);e=len(v);rows=4
    normal=[];dist=[]
    for x in local:
        nearest=None
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            delta=b-a;t=np.clip((x-a)@delta/(delta@delta),0,1);r=x-a-t*delta;d=np.linalg.norm(r)
            if nearest is None or d<nearest[0]:nearest=(d,r/d)
        dist.append(nearest[0]);normal.append(nearest[1])
    normal=array(np.tile(normal,(cells,1)));distance=array(np.tile(dist,cells));h=array(np.full(n,.6))
    domain=SimpleNamespace(dim=2,min=array([-1,-1]),max=array([2*width+1,2*height+1]),periodic=array([False,False],bool))
    slots=makeHashMapSlots(n,domain,array([.6]),device=device);positions2=array(q);grid=slots.update_device(positions2,h);geo=Geometry(array(v),2)
    search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,periodic=slots.periodicT,
        image_capacity=e+8,cell_capacity=e*64,device=device)
    adj=DeviceAdjacency(search,n,n*8,build_reverse=True);adj.update(array(np.pad(q,((0,0),(0,1))),vec),h);interactions=adj.check()
    batch=bindBoundaryActions(Evaluator(geo,[Request((0,0))],kernel=kernel,precision=precision,device=device,search=search).bind_device(adj))
    rho=array(np.ones(n));mass=array(np.full(n,.012));velocity=array(np.tile([.1,-.02],(n,1)));body_velocity=array([[0,0]])
    nu=array([.03]);calibration=array([.7]);fluid_acc=array(np.zeros((n,2)));kinds=array(np.zeros(n),int)
    fluid_offsets=array(np.arange(n+1)*4,int);fluid_neighbors=array((4*np.repeat(np.arange(cells),16)+np.tile(np.arange(4),n)).astype(np.int32),int)
    contact_body=array(np.zeros(n),int);spacing=array([.05]);owners=array(np.zeros(e),int);centers=array([translation.mean(axis=0)])
    angular_velocity=array([.07/max(width,height)]);status=wp.zeros(1,dtype=int,device=device)
    force=wp.empty((n,2),dtype=real,device=device);reactions=wp.empty((e,2),dtype=real,device=device);loads=wp.empty((1,3),dtype=real,device=device)
    return SimpleNamespace(**locals())

def morris_actions(d):
    common=dict(force=d.force,reactions=d.reactions,body_loads=d.loads,status=d.status)
    def call(rotating):
        return d.batch.morris_no_slip(d.velocity,d.body_velocity,d.rho,d.mass,d.nu,d.calibration,d.fluid_acc,d.kinds,
            d.fluid_offsets,d.fluid_neighbors,d.contact_body,d.distance,d.spacing,d.normal,d.owners,d.centers,
            rest_density=1.,angular_velocity=d.angular_velocity if rotating else None,**common)
    return {'morris_no_slip_loads':lambda:call(False),'morris_rotating_loads':lambda:call(True)}
