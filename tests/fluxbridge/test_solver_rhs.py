"""CPU-first direct boundary RHS with live solver state and final load buffers."""
from pathlib import Path
import os
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,DeviceAdjacency,Evaluator
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture

from warpSPH.modules.analyticBoundary.fluxbridgeActions import applyBoundaryRHS as apply, bindRigidBodyLoads
DEVICE=os.environ.get('FLUXBRIDGE_TEST_DEVICE','cpu')


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('body_count',[1,2])
def test_original_state_final_rhs_load_balance_residency_and_stale_positions(precision,body_count,monkeypatch):
    real=getattr(wp,precision);dtype=getattr(torch,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    q=np.array([[.2,.3],[.7,.4],[3,3]],dtype=precision);h=np.array([.9,.9,.9],dtype=precision)
    v=np.array([[[0,0],[1,0],[0,1]],[[1,0],[1,1],[0,1]]],dtype=precision)
    geo=Geometry(wp.array(v,dtype=real,device=DEVICE),2)
    grid=ParticleHashFixture(q,h,precision=precision,device=DEVICE)
    search=DeviceSearch(geo,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=2048,device=DEVICE)
    adj=DeviceAdjacency(search,3,6,build_reverse=False)
    adj.update(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=DEVICE),wp.array(h,dtype=real,device=DEVICE))
    wp.synchronize_device(DEVICE) # Explicit fixture/setup dependency before Torch consumption.
    batch=Evaluator(geo,[],kernel='w6',precision=precision,device=DEVICE,search=search).bind_device(adj)
    def tensor(x,dt=dtype):return torch.tensor(x,dtype=dt,device=DEVICE)
    state=SimpleNamespace(positions=tensor(q),pressures=tensor([.1,-.03,.2]),densities=tensor([1.,1.1,.9]),
        masses=tensor([.3,.4,.5]),velocities=tensor([[.2,-.1],[.4,.2],[0,0]]),
        kinds=tensor([0,0,0],torch.int32),surfaceIndicators=tensor([0,0,0],torch.int32))
    gravity=tensor([[0,-1.]]*3);body_acceleration=tensor([[.1,0.],[0.,.15]][:body_count])
    ub=tensor([[.02,0.]]*2);mu=tensor([.02,.03,.01]);owners=tensor([0,body_count-1],torch.int32)
    centers=tensor([[.35,.35],[.7,.7]][:body_count])
    normals=tensor([[[0.,1.]]*3]*body_count);free=tensor([False]*body_count,torch.bool)
    fluid_acc=tensor([[.1,.2],[.3,.1],[.2,-.1]]);fluid_rate=tensor([.2,.3,.4])
    acceleration=torch.empty_like(fluid_acc);rate=torch.empty_like(fluid_rate)
    pr=torch.empty((2,2),dtype=dtype,device=DEVICE);vr=torch.empty_like(pr)
    # Two contiguous RHS output planes, with a [pressure, viscosity] view for each body.
    booked=torch.empty((2,body_count,3),dtype=dtype,device=DEVICE)
    bodies=[SimpleNamespace(dynamic=True,representation=object(),load=None,
        linearVelocity=tensor([.02,-.03]),angularVelocity=tensor(.01),centerOfMass=centers[i],
        orientation=tensor(.2),mass=tensor(1.3+i),inertia=tensor(.7+i)) for i in range(body_count)]
    # Setup rejects precision mismatches before changing any body binding.
    with pytest.raises(ValueError, match='precision and device'):
        bindRigidBodyLoads(bodies,booked.to(torch.float64 if dtype==torch.float32 else torch.float32))
    assert all(body.load is None for body in bodies)
    pb,vb=bindRigidBodyLoads(bodies,booked)
    status=torch.zeros(1,dtype=torch.int32,device=DEVICE)
    def call():return apply(batch,state,gravity,body_acceleration,ub,mu,owners,centers,normals,free,fluid_acc,fluid_rate,
        acceleration=acceleration,density_rate=rate,pressure_element_loads=pr,pressure_body_loads=pb,
        viscous_element_loads=vr,viscous_body_loads=vb,status=status,rest_density=1.2)
    call();assert int(status.cpu()[0])==0
    budget=1e-5 if precision=='float32' else 1e-10
    force=(acceleration-fluid_acc)*state.masses[:,None]
    torch.testing.assert_close(force.sum(0)+pr.sum(0)+vr.sum(0),torch.zeros(2,dtype=dtype,device=DEVICE),atol=budget,rtol=budget)
    # Translate each published body torque to a common world origin.
    world=pb+vb
    torque=(state.positions[:,0]*force[:,1]-state.positions[:,1]*force[:,0]).sum()
    torque+=(world[:,2]+centers[:,0]*world[:,1]-centers[:,1]*world[:,0]).sum()
    assert abs(float(torque.cpu()))<=budget
    from warpSPH.rigidBody.stages import advanceBodies
    dt=.125
    expected=[]
    for i,body in enumerate(bodies):
        u=body.linearVelocity+world[i,:2]*dt/body.mass
        w=body.angularVelocity+world[i,2]*dt/body.inertia
        expected.append((u,w,body.centerOfMass+dt*u,body.orientation+dt*w))
    # A disabled gravity field previously allocated a particle-sized zero tensor per body.
    def unexpected_gravity(*args):
        raise AssertionError('rigid-body gravity evaluated a particle field')
    with monkeypatch.context() as patch:
        patch.setattr('warpSPH.rigidBody.stages.computeGravity',unexpected_gravity)
        advanceBodies(SimpleNamespace(state=state,adjacency=None),dt,None,
                      SimpleNamespace(rigidBodies=bodies,gravityConfig=SimpleNamespace(active=False)))
    for body,want in zip(bodies,expected):
        for actual,value in zip((body.linearVelocity,body.angularVelocity,body.centerOfMass,body.orientation),want):
            torch.testing.assert_close(actual,value,rtol=budget,atol=budget)
    # A uniform external acceleration acts on translation in addition to the wall force.
    from warpSPH.configurations.moduleConfigurations.gravity import GravityType
    down=tensor([0.,-1.])
    gravity_config=SimpleNamespace(active=True,type=GravityType.Directional,direction=down,magnitude=.5)
    expected=[]
    for i,body in enumerate(bodies):
        u=body.linearVelocity+(world[i,:2]/body.mass+.5*down)*dt
        w=body.angularVelocity+world[i,2]*dt/body.inertia
        expected.append((u,w))
    with monkeypatch.context() as patch:
        patch.setattr('warpSPH.rigidBody.stages.computeGravity',unexpected_gravity)
        advanceBodies(SimpleNamespace(state=state,adjacency=None),dt,None,
                      SimpleNamespace(rigidBodies=bodies,gravityConfig=gravity_config))
    for body,(u,w) in zip(bodies,expected):
        torch.testing.assert_close(body.linearVelocity,u,rtol=budget,atol=budget)
        torch.testing.assert_close(body.angularVelocity,w,rtol=budget,atol=budget)
    # Fluid-only acceleration can change independently of both wall loads.
    original_acceleration=acceleration.clone()
    original_loads=booked.clone()
    fluid_delta=tensor([.25,-.1])
    fluid_acc.add_(fluid_delta)
    call()
    torch.testing.assert_close(acceleration,original_acceleration+fluid_delta,atol=budget,rtol=budget)
    torch.testing.assert_close(booked,original_loads,atol=budget,rtol=budget)
    pointers=[x.data_ptr() for x in (acceleration,rate,pr,vr,pb,vb)]
    def reject(*a,**k):raise AssertionError('runtime allocation/readback/synchronization')
    with monkeypatch.context() as p:
        from warpSPHBoundaries.validation.execution import install_blocks
        install_blocks(p.setattr,wp.get_device(DEVICE),True)
        p.setattr(wp.array,'numpy',reject);p.setattr(wp,'synchronize',reject);p.setattr(wp,'synchronize_device',reject)
        p.setattr(wp.get_device(DEVICE).get_allocator(),'allocate',reject)
        p.setattr(torch,'empty',reject);p.setattr(torch,'zeros',reject)
        state.velocities.fill_(.1);call()
    assert pointers==[x.data_ptr() for x in (acceleration,rate,pr,vr,pb,vb)]
    assert int(status.cpu()[0])==0
    if wp.get_device(DEVICE).is_cuda:
        torch_stream=torch.cuda.Stream(device=DEVICE)
        torch_stream.wait_stream(torch.cuda.current_stream(DEVICE))
        with torch.cuda.stream(torch_stream):
            with wp.ScopedStream(wp.stream_from_torch(torch_stream)):
                with wp.ScopedCapture(device=DEVICE) as capture:call()
                state.positions.add_(.1);wp.capture_launch(capture.graph)
        torch.cuda.current_stream(DEVICE).wait_stream(torch_stream)
    else:state.positions.add_(.1);call()
    assert int(status.cpu()[0])==7
    for out in (acceleration,rate,pr,vr,pb,vb):assert bool(torch.isnan(out).all().cpu())
    state.positions.copy_(tensor(q));call();assert int(status.cpu()[0])==0
