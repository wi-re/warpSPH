from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindBoundaryActions
"""CPU-first independent W^4 grad W check for shifting."""
from functools import lru_cache
import os
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge._triangle_direct_jets import functions
from chain_reference import reference

DEVICE=os.environ.get('FLUXBRIDGE_TEST_DEVICE','cpu')

def oracle(v,q,h,power,order):
    radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
    v=(v-q)/h;orientation=np.sign(np.linalg.det((v[1:]-v[0]).T));result=np.zeros(2)
    z,w=np.polynomial.legendre.leggauss(order)
    for a,b in zip(v,np.roll(v,-1,axis=0)):
        delta=b-a;length=np.linalg.norm(delta);t=delta/length;normal=orientation*np.array([t[1],-t[0]])
        s=a@t;c=abs(a@normal)
        if c>=1:continue
        cut=np.sqrt(1-c*c);lower=max(s,-cut);upper=min(s+length,cut)
        if upper<=lower:continue
        breaks=sorted(set([lower,upper]+([0.] if lower<0<upper else [])))
        for lo,hi in zip(breaks[:-1],breaks[1:]):
            points=lo+(hi-lo)*(z+1)/2;r=np.sqrt(points*points+c*c)
            shape=np.maximum(1-r,0)**power*sum(a*r**j for j,a in enumerate(radial))
            result-=norm**5/(5*h**9)*normal*np.sum(w*shape**5)*(hi-lo)/2
    return result


@lru_cache(None)
def kernel(precision,power):
    from warpSPHBoundaries.fluxbridge._triangle_tensile import functions as tensile_functions
    api=tensile_functions(precision,power);real,vec,poly=api.real,api.vec,api.polynomial
    @wp.kernel(module='unique',enable_backward=False)
    def run(a:vec,b:vec,c:vec,q:vec,h:real,radial:poly,norm:real,out:wp.array(dtype=real)):
        value=api.gradient(a,b,c,q,h,radial,norm)
        out[0]=value[0];out[1]=value[1]
    return api,run


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('power',[4,6,8])
@pytest.mark.parametrize('case',range(7))
def test_tensile_physical_gradient(precision,power,case):
    _,v,q,h,_=reference.fixtures(0)[case];v=np.array(v,dtype=precision);q=np.array(q,dtype=precision)
    radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
    api,run=kernel(precision,power);out=wp.empty(2,dtype=api.real,device=DEVICE)
    wp.launch(run,1,inputs=[*(api.vec(*x) for x in v),api.vec(*q),api.real(h),api.polynomial(*radial),api.real(norm),out],device=DEVICE)
    fine=oracle(v.astype(float),q.astype(float),h,power,160);coarse=oracle(v.astype(float),q.astype(float),h,power,100)
    budget=1e-5 if precision=='float32' else 1e-10
    assert np.max(abs(fine-coarse)/(1+abs(fine)))<=budget/4
    assert np.max(abs(out.numpy()-fine)/(1+abs(fine)))<=budget,(case,precision,power,out.numpy(),fine)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('power',[4,6,8])
@pytest.mark.parametrize('scale',[1.,.001])
def test_live_tensile_shift_and_physical_scale(precision,power,scale,monkeypatch):
    from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,DeviceAdjacency
    from test_direct_constant_consumers import construct,scaled
    from chain_search import search_for,block
    from chain_reference import boundary_oracle
    kernel_name={4:'w2',6:'w4',8:'w6'}[power];d=construct(precision,kernel_name)
    v=np.asarray(d.v*scale,dtype=precision);q=np.asarray(d.q*scale,dtype=precision);h=np.asarray(d.h*scale,dtype=precision)
    v[1]=v[1,::-1]  # Both windings must give the same shared-mesh wall term.
    geo=Geometry(d.array(v),2);search,grid=search_for(geo,q,h);adj=DeviceAdjacency(search,3,9)
    adj.update(d.array(np.pad(q,((0,0),(0,1))),d.vec),d.array(h))
    batch=bindBoundaryActions(Evaluator(geo,[Request((0,0))],kernel=kernel_name,precision=precision,device=DEVICE,search=search).bind_device(adj))
    out=wp.empty((3,2),dtype=d.real,device=DEVICE);m=np.asarray(d.m*scale**2,dtype=precision);mass=d.array(m)
    rho0=1.2;packing=.87;R=.2;budget=1e-5 if precision=='float32' else 1e-10
    radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
    expected=np.zeros((3,2));coarse=np.zeros_like(expected)
    for order,target in ((160,expected),(112,coarse)):
        for i in range(3):
            r0=np.sqrt(float(m[i])/rho0)/{4:1.897367,6:2.171239,8:2.41523}[power]/float(h[i])
            W0=norm/float(h[i])**2*(1-r0)**power*sum(c*r0**j for j,c in enumerate(radial))
            for tri in v:
                G=boundary_oracle(tuple(tri.astype(float).ravel()),tuple(q[i].astype(float)),float(h[i]),power,order)[1:3]
                tens=oracle(tri.astype(float),q[i].astype(float),float(h[i]),power,order)
                target[i]+=packing*rho0/float(d.rho[i])*.25*(G+R*tens/W0**4)
    scaled(expected,coarse,budget/4)
    def apply():batch.shift_raw(d.Rho,rest_density=rho0,out=out,status=d.status,packing=packing,tensile_coefficient=R,mass=mass)
    apply();assert d.status.numpy()[0]==0;scaled(out.numpy(),expected,budget)
    batch.shift_raw(d.Rho,rest_density=rho0,out=out,status=d.status,packing=packing,
                    tensile_coefficient=R,mass=mass,volume_weighted=True)
    assert d.status.numpy()[0]==0;scaled(out.numpy(),4*expected,budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(DEVICE),True);apply()
    if wp.get_device(DEVICE).is_cuda:
        with wp.ScopedCapture(device=DEVICE) as capture:apply()
        wp.capture_launch(capture.graph);scaled(out.numpy(),expected,budget)
    # The reference scale is recomputed from changed original masses on replay.
    mass.assign(np.asarray(m*.8,dtype=precision));apply()
    assert d.status.numpy()[0]==0 and not np.allclose(out.numpy(),expected,rtol=1e-6,atol=1e-6)
    mass.fill_(0.);apply();assert d.status.numpy()[0]!=0 and np.isnan(out.numpy()).all()


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('power',[4,6,8])
def test_tensile_ordinary_random_positions(precision,power):
    rng=np.random.default_rng(21);queries=None
    for selected_precision in ('float32','float64'):
        for selected_power in (4,6,8):
            current=rng.uniform(-.3,1.1,(32,2))
            if (selected_precision,selected_power)==(precision,power):queries=current.astype(precision)
    v=np.array([[0,0],[1,0],[.2,.8]],dtype=precision);api,run=kernel(precision,power);out=wp.empty(2,dtype=api.real,device=DEVICE)
    radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
    budget=1e-5 if precision=='float32' else 1e-10
    for q in queries:
        wp.launch(run,1,inputs=[*(api.vec(*x) for x in v),api.vec(*q),api.real(1.),api.polynomial(*radial),api.real(norm),out],device=DEVICE)
        fine=oracle(v.astype(float),q.astype(float),1.,power,160);coarse=oracle(v.astype(float),q.astype(float),1.,power,112)
        assert np.max(abs(fine-coarse)/(1+abs(fine)))<=budget/4
        assert np.max(abs(out.numpy()-fine)/(1+abs(fine)))<=budget,(precision,power,q,out.numpy(),fine)
