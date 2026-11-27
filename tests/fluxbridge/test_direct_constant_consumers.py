from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindBoundaryActions
"""Independent CPU-first physical consumer and final-load checks."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,DeviceAdjacency
from chain_search import search_for,block
from chain_reference import boundary_oracle
from chain_reference import cone_oracle,evaluate as geometry_evaluate

DEVICE=os.environ.get('FLUXBRIDGE_TEST_DEVICE','cpu')


def timing_fixture():
    original=sys.path[:]
    try:
        sys.path.insert(0,str(Path(__file__).parents[2]/'scripts/bench'))
        from chain_fixtures import fixture,action
        return fixture,action
    finally:sys.path[:]=original


def construct(precision,kernel='w6'):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v=np.array([[[0,0],[.8,0],[0,.8]],[[.8,0],[.8,.8],[0,.8]],
                [[-.6,0],[-.1,0],[-.6,.7]]],dtype=precision)
    q=np.array([[.18,.22],[.65,.4],[3,3]],dtype=precision)
    h=np.array([.9,.8,.9],dtype=precision)
    g=Geometry(wp.array(v,dtype=real,device=DEVICE),2)
    search,grid=search_for(g,q,h)
    adj=DeviceAdjacency(search,len(q),len(q)*len(v),build_reverse=False)
    adj.update(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=DEVICE),wp.array(h,dtype=real,device=DEVICE))
    requests=[Request((0,0)),Request((0,0),(0,)),Request((0,0),(1,)),
              Request((0,0),(0,0)),Request((0,0),(0,1)),Request((0,0),(1,1)),
              Request((1,0)),Request((0,1)),Request((1,0),(0,)),Request((1,0),(1,)),
              Request((0,1),(0,)),Request((0,1),(1,))]
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=DEVICE,search=search)
    b=bindBoundaryActions(ev.bind_device(adj))
    def array(x,dtype=real):return wp.array(np.array(x),dtype=dtype,device=DEVICE)
    owners=np.array([0,0,1]);centers=np.array([[.4,.4],[-.4,.2]],dtype=precision)
    p=np.array([-.05,.02,3.],dtype=precision);s=np.array([-1.,1.,1.],dtype=precision)
    rho=np.array([1.1,.9,1.],dtype=precision);m=np.array([.7,.4,.5],dtype=precision)
    hydro=np.array([[[-.3,-.7],[.2,-.9],[0,-1]],[[.4,-.2],[.6,-.1],[.1,-.8]]],dtype=precision)
    velocity=np.array([[.4,-.2],[-.3,.6],[.1,.2]],dtype=precision)
    ub=np.array([[.02,-.01],[.02,-.01],[.1,.04]],dtype=precision)
    mu=np.array([.03,.04,.01],dtype=precision)
    normals=np.array([[[0,1]]*3,[[1,0]]*3],dtype=precision)
    slip=np.array([False,True])
    fields=np.array([[1.,.4],[-.3,.7],[.8,-.2]],dtype=precision)
    return SimpleNamespace(**locals(),status=wp.zeros(1,dtype=int,device=DEVICE),
        force=wp.empty((3,2),dtype=real,device=DEVICE),reactions=wp.empty((3,2),dtype=real,device=DEVICE),
        body_loads=wp.empty((2,3),dtype=real,device=DEVICE),
        P=array(p),S=array(s),Rho=array(rho),Mass=array(m),Hydro=array(hydro),Owners=array(owners,int),Centers=array(centers),
        Velocity=array(velocity),Ub=array(ub),Mu=array(mu),Normals=array(normals),Slip=array(slip,bool),Fields=array(fields))


def reference(d,order=128):
    power={'w2':4,'w4':6,'w6':8}[d.kernel]
    return np.array([[boundary_oracle(tuple(v.astype(float).ravel()),tuple(q.astype(float)),float(h),power,order)
                      for v in d.v] for q,h in zip(d.q,d.h)])


def scaled(actual,expected,budget):
    error=float(np.max(abs(actual-expected)/(1+abs(expected)),initial=0))
    target=os.environ.get('FLUXBRIDGE_ORACLE_REPORT')
    if target:
        import json
        with open(target,'a') as report:
            report.write(json.dumps(dict(test=os.environ.get('PYTEST_CURRENT_TEST'),error=error,budget=budget,shape=np.shape(actual)))+'\n')
    assert error<=budget,(actual,expected)



@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
def test_shared_frontend_integrals_and_live_constant_interpolation(precision,kernel,monkeypatch):
    d=construct(precision,kernel);budget=1e-5 if precision=='float32' else 1e-10
    out=wp.empty((3,12),dtype=d.real,device=DEVICE);field=wp.empty((3,12,2),dtype=d.real,device=DEVICE)
    d.b.raw_batch.launch(out=out,status=d.status);d.b.raw_batch.interpolate_device(d.Fields,out=field,status=d.status)
    z=reference(d);scaled(z,reference(d,80),budget/4)
    scaled(out.numpy(),z[:,:,:12].sum(1),budget)
    scaled(field.numpy(),np.einsum('qer,ec->qrc',z[:,:,:12],d.fields),budget)
    assert d.status.numpy()[0]==0
    assert d.ev.plan is None
    assert d.b.raw_batch.work.size==d.b.raw_batch.pairs.size==d.b.raw_batch.values.size==0
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True)
        d.Fields.fill_(.25);d.b.raw_batch.interpolate_device(d.Fields,out=field,status=d.status)
    scaled(field.numpy(),np.repeat((.25*z[:,:,:12].sum(1))[:,:,None],2,axis=2),budget)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('normal_pressure',[False,True])
def test_pressure_particle_force_element_reactions_and_body_torque(precision,kernel,normal_pressure):
    d=construct(precision,kernel);budget=1e-5 if precision=='float32' else 1e-10;packing=.87
    d.b.pressure(d.P,d.S,d.Rho,d.Mass,d.Hydro,d.Owners,d.Centers,force=d.force,reactions=d.reactions,
                 body_loads=d.body_loads,status=d.status,packing=packing,normal_pressure=normal_pressure)
    assert d.status.numpy()[0]==0
    f,reaction,loads,clamped=pressure_reference(d,normal_pressure=normal_pressure)
    assert clamped,'fixture must exercise the body pressure limiter'
    for actual,expected in ((d.force.numpy(),f),(d.reactions.numpy(),reaction),(d.body_loads.numpy(),loads)):scaled(actual,expected,budget)
    scaled(d.force.numpy().sum(0)+d.reactions.numpy().sum(0),np.zeros(2),budget)


def pressure_reference(d,*,normal_pressure=False,hydro=None):
    packing=.87
    hydro=d.hydro.astype(float) if hydro is None else hydro
    z=reference(d);f=np.zeros((3,2));reaction=np.zeros((3,2));loads=np.zeros((2,3))
    clamped=False
    for qi in range(3):
        for body in range(2):
            ids=np.where(d.owners==body)[0];G=packing*z[qi,ids,1:3].sum(0)
            field=hydro[body,qi]
            if normal_pressure:field=G*(field@G)/(G@G) if G@G else np.zeros(2)
            A=packing*np.einsum('a,eaj->j',field,z[qi,ids,8:12].reshape(-1,2,2))
            pp=max(float(d.p[qi]),0);ratio=(A@G)/max(G@G,(1e-5*packing/float(d.h[qi]))**2)
            removed=min(ratio+pp,0) if ratio<0 else 0.;clamped|=removed<0
            for e in ids:
                re=float(d.m[qi])*packing/float(d.rho[qi])*((pp+float(d.s[qi])*float(d.p[qi])-removed)*z[qi,e,1:3]+field@z[qi,e,8:12].reshape(2,2))
                reaction[e]+=re;f[qi]-=re;loads[body,:2]+=re
                lever=d.q[qi].astype(float)-d.centers[body].astype(float);loads[body,2]+=lever[0]*re[1]-lever[1]*re[0]
    return f,reaction,loads,clamped


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('approach',[False,True])
def test_continuity_and_mirror_viscosity_loads(precision,kernel,approach):
    d=construct(precision,kernel);budget=1e-5 if precision=='float32' else 1e-10;packing=.87
    rate=wp.empty(3,dtype=d.real,device=DEVICE)
    d.b.continuity(d.Velocity,d.Ub,d.Rho,out=rate,status=d.status,packing=packing)
    assert d.status.numpy()[0]==0
    z=reference(d);slip=d.velocity[:,None]-d.ub[None]
    expected=2*d.rho*packing*np.einsum('qej,qej->q',slip,z[:,:,1:3])
    scaled(rate.numpy(),expected,budget)
    d.b.mirror_viscosity(d.Velocity,d.Ub,d.Rho,d.Mass,d.Mu,d.Owners,d.Centers,d.Normals,d.Slip,
        force=d.force,reactions=d.reactions,body_loads=d.body_loads,status=d.status,packing=packing,approach_only=approach)
    assert d.status.numpy()[0]==0
    f=np.zeros((3,2));reaction=np.zeros((3,2));loads=np.zeros((2,3))
    for qi in range(3):
        for e in range(3):
            body=d.owners[e];relative=slip[qi,e].astype(float)
            if d.slip[body]:
                normal=d.normals[body,qi];speed=relative@normal
                if approach:speed=min(speed,0.)
                relative=speed*normal
            re=2*float(d.m[qi])*float(d.mu[qi])*packing/float(d.rho[qi])*z[qi,e,14]*relative
            f[qi]-=re;reaction[e]+=re;loads[body,:2]+=re
            lever=d.q[qi]-d.centers[body];loads[body,2]+=lever[0]*re[1]-lever[1]*re[0]
    for actual,expected in ((d.force.numpy(),f),(d.reactions.numpy(),reaction),(d.body_loads.numpy(),loads)):scaled(actual,expected,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
def test_density_consistency_detector_and_shifting_consumers(precision,kernel):
    d=construct(precision,kernel);budget=1e-5 if precision=='float32' else 1e-10;packing=.87;rho0=1.2
    z=reference(d);out=wp.empty(3,dtype=d.real,device=DEVICE)
    d.b.density(d.Rho,rest_density=rho0,out=out,status=d.status,packing=packing)
    assert d.status.numpy()[0]==0;scaled(out.numpy(),d.rho+rho0*packing*z[:,:,0].sum(1),budget)
    fluid=np.array([[[.4,.1],[.1,.6]],[[.1,.03],[.03,.2]],[[0,0],[0,0]]],dtype=precision)
    inverse=wp.empty((3,2,2),dtype=d.real,device=DEVICE)
    d.b.renormalize(d.array(fluid),inverse=inverse,minimum=out,status=d.status,packing=packing)
    assert d.status.numpy()[0]==0
    matrix=fluid+packing*z[:,:,8:12].sum(1).reshape(-1,2,2)
    matrix[2]=0. # Exact disjoint support; remove Green-oracle roundoff before inversion.
    scaled(inverse.numpy(),np.linalg.pinv(matrix,hermitian=True),budget)
    scaled(out.numpy(),np.min(abs(np.linalg.eigvalsh(matrix)),axis=1),budget)
    vector=wp.empty((3,2),dtype=d.real,device=DEVICE)
    for volume in (False,True):
        d.b.concentration_gradient(d.Rho,rest_density=rho0,out=vector,status=d.status,packing=packing,summation_density=volume)
        expected=packing*z[:,:,1:3].sum(1)
        if volume:expected*=rho0/d.rho[:,None]
        scaled(vector.numpy(),expected,budget)
        d.b.shift_raw(d.Rho,rest_density=rho0,out=vector,status=d.status,packing=packing,volume_weighted=volume)
        expected=packing*z[:,:,1:3].sum(1)*rho0/d.rho[:,None]*(1. if volume else .25)
        scaled(vector.numpy(),expected,budget)
    with pytest.raises(ValueError):d.b.shift_raw(d.Rho,rest_density=rho0,out=vector,status=d.status,tensile_coefficient=.2)
    fluid_cover=np.array([[.2,-.3],[-.1,.2],[0,0]],dtype=precision);nw=.8;half=.7
    cover=d.array(fluid_cover)
    d.b.cover_axis(cover,number_density=nw,out=vector,status=d.status)
    assert d.status.numpy()[0]==0
    C=fluid_cover.astype(float).copy()
    for qi in range(3):
        for v in d.v:C[qi]-=nw*np.pi*float(d.h[qi])**3/3*cone_oracle(v.astype(float),d.q[qi].astype(float),float(d.h[qi]))
    length=np.linalg.norm(C,axis=1);axes=np.divide(C,length[:,None],out=np.zeros_like(C),where=length[:,None]!=0)
    scaled(vector.numpy(),axes,budget)
    area=wp.empty(3,dtype=d.real,device=DEVICE)
    # The zero-cover row uses the full count, so its wedge axis may be arbitrary.
    nonzero_axes=axes.copy();nonzero_axes[length==0]=[1,0]
    d.b.sector_area(d.array(nonzero_axes),half,out=area,status=d.status)
    expected_area=np.array([sum(geometry_evaluate('float64',v.astype(float),q.astype(float),float(h),axis,half)[0] for v in d.v)
                            for q,h,axis in zip(d.q,d.h,nonzero_axes)])
    scaled(area.numpy(),expected_area,budget)
    wedge_counts=np.array([.05,.1,.2],dtype=precision);full_counts=np.array([.1,.3,0.],dtype=precision)
    mask=wp.empty(3,dtype=int,device=DEVICE)
    d.b.detect_surface(cover,d.array(wedge_counts),d.array(full_counts),number_density=nw,half_angle=half,out=mask,status=d.status)
    assert d.status.numpy()[0]==0
    full_area=np.array([sum(geometry_evaluate('float64',v.astype(float),q.astype(float),float(h),[1,0],np.pi)[0] for v in d.v)
                       for q,h in zip(d.q,d.h)])
    expected=np.where(length>1e-12,wedge_counts+nw*expected_area,full_counts+nw*full_area)<.5
    np.testing.assert_array_equal(mask.numpy(),expected.astype(int))


@pytest.mark.parametrize('precision',['float32','float64'])
def test_characteristic_speed_and_directional_support(precision):
    d=construct(precision);budget=1e-5 if precision=='float32' else 1e-10
    ub=np.array([[.02,-.01],[.1,.04]],dtype=precision);pinned=np.array([False,True]);noslip=np.array([True,False])
    out=wp.empty(3,dtype=d.real,device=DEVICE)
    d.b.characteristic_velocity(d.Owners,d.Velocity,d.array(ub),d.array(pinned,bool),d.array(noslip,bool),out=out,status=d.status)
    assert d.status.numpy()[0]==0
    z=reference(d);expected=np.zeros(3);directions=np.zeros((2,3,2),dtype=precision)
    for qi in range(3):
        for body in range(2):
            ids=np.where(d.owners==body)[0];G=z[qi,ids,1:3].sum(0);normal=G/np.linalg.norm(G) if np.linalg.norm(G) else np.zeros(2)
            w=d.velocity[qi]-ub[body];wn=(w@normal)*normal;wt=w-wn
            rel=ub[body]+wt-wn-d.velocity[qi]
            if noslip[body]:rel=ub[body]-wt-d.velocity[qi]
            if pinned[body]:rel=-d.velocity[qi]
            directions[body,qi]=rel
            extreme=max(geometry_evaluate('float64',d.v[e].astype(float),d.q[qi].astype(float),float(d.h[qi]),rel,np.pi)[1] for e in ids)
            expected[qi]=max(expected[qi],np.linalg.norm(rel)*extreme)
    scaled(out.numpy(),expected,budget)
    ext=wp.empty((2,3),dtype=d.real,device=DEVICE)
    d.b.direction_extreme(d.Owners,d.array(directions),out=ext,status=d.status)
    assert d.status.numpy()[0]==0
    scaled(np.max(ext.numpy()*np.linalg.norm(directions,axis=-1),axis=0),expected,budget)


@pytest.mark.parametrize('bad',['mass','density','pressure','hydro','owner','stale','overflow','offsets','result'])
def test_physical_failure_gates_all_loads_and_recovers(bad):
    d=construct('float64')
    def apply():d.b.pressure(d.P,d.S,d.Rho,d.Mass,d.Hydro,d.Owners,d.Centers,force=d.force,reactions=d.reactions,body_loads=d.body_loads,status=d.status)
    apply();expected=[x.numpy().copy() for x in (d.force,d.reactions,d.body_loads)]
    if bad=='mass':d.Mass.fill_(-1.)
    if bad=='density':d.Rho.zero_()
    if bad=='pressure':d.P.fill_(wp.nan)
    if bad=='hydro':d.Hydro.fill_(wp.inf)
    if bad=='owner':d.Owners.fill_(3)
    if bad=='stale':d.adj.geometry_generation.fill_(-1)
    if bad=='overflow':d.adj.live_count.fill_(100)
    if bad=='offsets':d.adj.offsets.fill_(100)
    if bad=='result':d.Mass.fill_(1.e308);d.P.fill_(1.e308)
    apply();assert d.status.numpy()[0]!=0
    for value in (d.force,d.reactions,d.body_loads):assert np.isnan(value.numpy()).all()
    d.Mass.assign(d.m);d.Rho.assign(d.rho);d.P.assign(d.p);d.Hydro.assign(d.hydro);d.Owners.assign(d.owners)
    d.adj.update(d.adj.positions,d.adj.supports);apply()
    assert d.status.numpy()[0]==0
    for a,b in zip((d.force,d.reactions,d.body_loads),expected):scaled(a.numpy(),b,1.e-10)


@pytest.mark.parametrize('precision',['float32','float64'])
def test_physical_actions_allocate_nothing_and_updates_are_live(precision,monkeypatch):
    d=construct(precision)
    def apply():d.b.pressure(d.P,d.S,d.Rho,d.Mass,d.Hydro,d.Owners,d.Centers,force=d.force,reactions=d.reactions,body_loads=d.body_loads,status=d.status)
    apply()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True)
        d.Mass.zero_();d.P.fill_(.3);apply()
    assert d.status.numpy()[0]==0
    for x in (d.force,d.reactions,d.body_loads):np.testing.assert_array_equal(x.numpy(),0.)
    d.Mass.assign(d.m)
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:apply()
        d.Mass.zero_();wp.capture_launch(capture.graph)
        for x in (d.force,d.reactions,d.body_loads):np.testing.assert_array_equal(x.numpy(),0.)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('normal_pressure',[False,True])
def test_complete_constant_wall_rhs_and_loads(precision,kernel,normal_pressure,monkeypatch):
    d=construct(precision,kernel);budget=1e-5 if precision=='float32' else 1e-10
    packing=.87
    gravity=d.array([[.1,-.5],[.3,-.6],[0.,-.7]])
    body_acceleration=d.array([[.2,.1],[-.1,.05]])
    rho0=1.2
    d.Hydro.assign(rho0*(gravity.numpy()[None]-body_acceleration.numpy()[:,None]))
    d.b.pressure(d.P,d.S,d.Rho,d.Mass,d.Hydro,d.Owners,d.Centers,force=d.force,reactions=d.reactions,
        body_loads=d.body_loads,status=d.status,packing=packing,normal_pressure=normal_pressure)
    pf,pr,pb=[x.numpy().copy() for x in (d.force,d.reactions,d.body_loads)]
    d.b.mirror_viscosity(d.Velocity,d.Ub,d.Rho,d.Mass,d.Mu,d.Owners,d.Centers,d.Normals,d.Slip,
        force=d.force,reactions=d.reactions,body_loads=d.body_loads,status=d.status,packing=packing)
    vf,vr,vb=[x.numpy().copy() for x in (d.force,d.reactions,d.body_loads)]
    rate=wp.empty(3,dtype=d.real,device=DEVICE)
    d.b.continuity(d.Velocity,d.Ub,d.Rho,out=rate,status=d.status,packing=packing)
    cr=rate.numpy().copy()
    fluid_acc=np.array([[.2,-.1],[.03,.02],[.4,.1]],dtype=precision)
    fluid_rate=np.array([.3,-.2,.7],dtype=precision)
    acceleration=wp.empty_like(d.force);density_rate=wp.empty_like(rate)
    v_reactions=wp.empty_like(d.reactions);v_loads=wp.empty_like(d.body_loads)
    fluid_a=d.array(fluid_acc);fluid_r=d.array(fluid_rate);kinds=d.array([0,0,0],int);surface=d.array([0,0,1],int)
    def apply():return d.b.delta_sph_rhs(d.P,surface,kinds,d.Rho,d.Mass,gravity,body_acceleration,d.Velocity,d.Ub,d.Mu,
        d.Owners,d.Centers,d.Normals,d.Slip,fluid_a,fluid_r,acceleration=acceleration,density_rate=density_rate,
        pressure_reactions=d.reactions,pressure_loads=d.body_loads,viscous_reactions=v_reactions,viscous_loads=v_loads,
        status=d.status,rest_density=rho0,packing=packing,normal_pressure=normal_pressure)
    apply();assert d.status.numpy()[0]==0
    scaled(acceleration.numpy(),fluid_acc+(pf+vf)/d.m[:,None],budget)
    scaled(density_rate.numpy(),fluid_rate+cr,budget)
    for x,z in zip((d.reactions,d.body_loads,v_reactions,v_loads),(pr,pb,vr,vb)):scaled(x.numpy(),z,budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True)
        kinds.fill_(1);apply()
    assert d.status.numpy()[0]==0
    scaled(acceleration.numpy(),fluid_acc,budget);scaled(density_rate.numpy(),fluid_rate,budget)
    for x in (d.reactions,d.body_loads,v_reactions,v_loads):np.testing.assert_array_equal(x.numpy(),0.)
    kinds.zero_()
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:apply()
        d.P.fill_(wp.nan);wp.capture_launch(capture.graph)
    else:d.P.fill_(wp.nan);apply()
    assert d.status.numpy()[0]!=0
    for x in (acceleration,density_rate,d.reactions,d.body_loads,v_reactions,v_loads):assert np.isnan(x.numpy()).all()


def test_metadata_and_alias_reject_before_writes():
    d=construct('float64')
    scalar=Evaluator(d.g,[Request((0,0))],kernel='w6',precision='float64',device=DEVICE,search=d.search).bind_device(d.adj)
    before=d.Fields.numpy().copy()
    with pytest.raises(ValueError):scalar.interpolate_device(d.Fields,out=d.Fields.reshape((3,1,2)),status=d.status)
    np.testing.assert_array_equal(d.Fields.numpy(),before)
    with pytest.raises(ValueError):scalar.launch(out=wp.empty((3,1),dtype=wp.float32,device=DEVICE),status=d.status)



@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('operator',['resistance_loads','pressure_loads','viscosity_loads','delta_sph_rhs'])
def test_loads_preserve_the_same_mass_when_particles_are_split(precision,operator):
    fixture,action=timing_fixture()
    small=fixture(precision,DEVICE,3);call,outputs,_=action(small,operator);call()
    truth=[out.numpy().copy() for out in outputs]
    copies=4096;large=fixture(precision,DEVICE,3*copies)
    large.m=large.m/np.array(copies,dtype=precision);large.Mass.assign(np.tile(large.m,copies))
    call,outputs,_=action(large,operator);call();assert large.status.numpy()[0]==0
    budget=1e-5 if precision=='float32' else 1e-10
    for index,(out,expected) in enumerate(zip(outputs,truth)):
        if operator=='delta_sph_rhs' and index<2:
            expected=np.tile(expected,(copies,1) if expected.ndim==2 else copies)
        elif index==0 or (operator=='resistance_loads' and index==2):
            expected=np.tile(expected/copies,(copies,1) if expected.ndim==2 else copies)
        scaled(out.numpy(),expected,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('operator',['pressure_loads','delta_sph_rhs'])
def test_original_repeated_mass_pressure_failure_against_independent_oracle(precision,operator):
    # Preserve the previously failing 8,190-query diagnostic exactly: no mass
    # splitting, tolerance changes or comparison against another runtime path.
    fixture,action=timing_fixture();d=fixture(precision,DEVICE,8192)
    hydro=None
    if operator=='delta_sph_rhs':
        gravity=np.array([[.1,-.5],[.3,-.6],[0.,-.7]],dtype=precision).astype(float)
        acceleration=np.array([[.2,.1],[-.1,.05]],dtype=precision).astype(float)
        hydro=gravity[None]-acceleration[:,None]
    _,reaction,loads,_=pressure_reference(d,hydro=hydro)
    call,outputs,_=action(d,operator);call();assert d.status.numpy()[0]==0
    expected=(reaction*(d.count//3),loads*(d.count//3))
    actual=outputs[1:3] if operator=='pressure_loads' else outputs[2:4]
    budget=1e-5 if precision=='float32' else 1e-10
    for out,truth in zip(actual,expected):scaled(out.numpy(),truth,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('operator',['resistance_loads','pressure_loads','viscosity_loads','delta_sph_rhs'])
def test_existing_reverse_adjacency_has_identical_physical_loads(precision,operator):
    fixture,action=timing_fixture()
    d=fixture(precision,DEVICE,3);call,outputs,_=action(d,operator);call()
    truth=[out.numpy().copy() for out in outputs]
    reverse=DeviceAdjacency(d.b.evaluator.device_search,3,9,build_reverse=True)
    reverse.update(d.adj.positions,d.adj.supports)
    d.adj=reverse;d.b=bindBoundaryActions(d.ev.bind_device(reverse))
    call,outputs,_=action(d,operator);call();assert d.status.numpy()[0]==0
    budget=1e-5 if precision=='float32' else 1e-10
    for actual,expected in zip(outputs,truth):scaled(actual.numpy(),expected,budget)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('components',[1,3,9])
def test_grouped_requests_preserve_order_duplicates_component_tiles_and_live_fields(precision,components,monkeypatch):
    d=construct(precision);order=(11,0,3,1,7,4,0,9,2,8,10,5,6,1,1,1,1,1,1)
    requests=[d.requests[j] for j in order]
    ev=Evaluator(d.g,requests,kernel='w6',precision=precision,device=DEVICE,search=d.search)
    batch=ev.bind_device(d.adj);original=np.asarray(np.arange(3*components).reshape(3,components)*.13-.4,dtype=precision)
    values=d.array(original);out=wp.empty((3,len(order),components),dtype=d.real,device=DEVICE);plain=wp.empty((3,len(order)),dtype=d.real,device=DEVICE)
    batch.launch(out=plain,status=d.status);batch.interpolate_device(values,out=out,status=d.status)
    z=reference(d)[:,:,:12][:,:,order];budget=1e-5 if precision=='float32' else 1e-10
    scaled(plain.numpy(),z.sum(1),budget);scaled(out.numpy(),np.einsum('qer,ec->qrc',z,original),budget)
    assert d.status.numpy()[0]==0
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True)
        values.fill_(-.35);batch.launch(out=plain,status=d.status);batch.interpolate_device(values,out=out,status=d.status)
    scaled(out.numpy(),np.repeat((-.35*z.sum(1))[:,:,None],components,axis=2),budget)
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:batch.interpolate_device(values,out=out,status=d.status)
        values.fill_(.17);wp.capture_launch(capture.graph)
        scaled(out.numpy(),np.repeat((.17*z.sum(1))[:,:,None],components,axis=2),budget)


@pytest.mark.parametrize('count',[196608,786432])
def test_w4_large_original_mass_body_force_reuses_current_element_reactions(monkeypatch,count):
    fixture,action=timing_fixture();d=fixture('float32',DEVICE,count,kernel='w4')
    call,outputs,_=action(d,'pressure_loads');call();assert d.status.numpy()[0]==0
    _,reaction,loads,_=pressure_reference(d);copies=d.count//3
    scaled(outputs[1].numpy(),reaction*copies,1e-5)
    scaled(outputs[2].numpy(),loads*copies,1e-5)
    owners=d.Owners.numpy();element=outputs[1].numpy();body=outputs[2].numpy()
    for b in range(len(body)):
        np.testing.assert_allclose(body[b,:2],element[owners==b].sum(0),atol=1e-5,rtol=1e-5)
    before=body.copy()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True);d.P.fill_(.12);call()
    assert d.status.numpy()[0]==0 and not np.array_equal(outputs[2].numpy(),before)
    element=outputs[1].numpy();body=outputs[2].numpy()
    for b in range(len(body)):
        np.testing.assert_allclose(body[b,:2],element[owners==b].sum(0),atol=1e-5,rtol=1e-5)


def test_triangle_solver_binding_rejects_disc_batch():
    geo = Geometry.discs(wp.zeros((1, 2), dtype=wp.float32, device=DEVICE),
                         wp.ones(1, dtype=wp.float32, device=DEVICE))
    search, grid = search_for(geo, [[0., 0.]], [1.])
    ev = Evaluator(geo, [Request((0, 0))], precision='float32', device=DEVICE, search=search)
    batch = ev.prepare_device(wp.zeros(1, dtype=wp.vec3, device=DEVICE),
                              wp.ones(1, dtype=wp.float32, device=DEVICE), pair_capacity=1)
    with pytest.raises(NotImplementedError, match='triangle areas'):
        bindBoundaryActions(batch)
