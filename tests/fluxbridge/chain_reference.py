"""Independent numerical references and explicit diagnostic fixture helpers."""
from functools import lru_cache
from types import SimpleNamespace
import os
import math
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge._triangle_sector import functions
from warpSPHBoundaries.fluxbridge._triangle_direct_jets import functions as differential
DEVICE=os.environ.get('FLUXBRIDGE_TEST_DEVICE','cpu')
@lru_cache(None)
def boundary_oracle(vertices,q,h,power,order):
    v=np.array(vertices).reshape(3,2);q=np.array(q);v=(v-q)/h
    coefficients,norm={4:((1,4,0,0),7/np.pi),6:((1,6,35/3,0),9/np.pi),8:((1,8,25,32),78/(7*np.pi))}[power]
    orientation=np.sign(np.linalg.det((v[1:]-v[0]).T))
    z,weights=np.polynomial.legendre.leggauss(order);nodes=(z+1)/2;weights=weights/2
    I=0.;g=np.zeros(2);H=np.zeros((2,2));m=np.zeros(2);C=np.zeros((2,2))
    def shape(r):
        p=sum(c*r**j for j,c in enumerate(coefficients))
        derivative=sum(j*c*r**(j-1) for j,c in enumerate(coefficients) if j)
        return np.maximum(1-r,0)**power*p,np.maximum(1-r,0)**(power-1)*((1-r)*derivative-power*p)
    for edge in range(3):
        a=v[edge];b=v[(edge+1)%3];delta=b-a;length=np.linalg.norm(delta);tangent=delta/length
        normal=orientation*np.array([tangent[1],-tangent[0]])
        foot=-a@tangent;distance=abs(a@normal)
        breaks=[0.,length]
        if 0<foot<length:breaks.append(foot)
        if distance<1:
            cut=np.sqrt(1-distance**2)
            breaks.extend(t for t in (foot-cut,foot+cut) if 0<t<length)
        breaks=sorted(breaks)
        for lo,hi in zip(breaks[:-1],breaks[1:]):
            points=a+(lo+(hi-lo)*nodes)[:,None]*tangent
            r=np.linalg.norm(points,axis=-1);measure=(hi-lo)*weights
            limit=np.minimum(1,1/r)
            rr=r[:,None]*limit[:,None]*nodes[None,:]
            W,_=shape(rr)
            inner=np.sum(weights[None,:]*nodes[None,:]*W,axis=-1)*limit**2
            I+=norm*(a@normal)*np.sum(measure*inner)
            W,dW=shape(r)
            g-=norm/h*normal*np.sum(measure*W)
            gradient=np.divide(dW,r,out=np.zeros_like(r),where=r!=0)[:,None]*points
            H+=norm/h**2*np.einsum('i,nj,n->ij',normal,gradient,measure)
            C-=norm*np.einsum('ni,j,n->ij',points,normal,measure*W)
            left=np.minimum(r,1);rr=left[:,None]+(1-left[:,None])*nodes[None,:]
            W,_=shape(rr);tail=np.sum(weights[None,:]*rr*W,axis=-1)*(1-left)
            m-=norm*h*normal*np.sum(measure*tail)
    C+=I*np.eye(2)
    return np.r_[I,g,H[0,0],H[0,1],H[1,1],m,C.ravel(),np.array([.4,-.3])@C,np.trace(H)]
@lru_cache(None)
def kernel(precision):
    api=functions(precision);d=differential(precision)
    real,vec=api.real,api.vec
    @wp.kernel(module='unique',enable_backward=False)
    def run(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,half:real,out:wp.array(dtype=real)):
        out[0]=api.sector_area(a,b,c,q,h,direction,half)
        out[1]=api.direction_extreme(a,b,c,q,h,direction)
        g=d.cone_gradient(a,b,c,q,h);out[2]=g[0];out[3]=g[1]
    return api,run

def evaluate(precision,v,q,h,direction,half):
    api,run=kernel(precision);out=wp.empty(4,dtype=api.real,device=DEVICE)
    wp.launch(run,1,inputs=[*(api.vec(*x) for x in v),api.vec(*q),api.real(h),api.vec(*direction),api.real(half),out],device=DEVICE)
    return out.numpy()

def cone_oracle(v,q,h,order=128):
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
            points=(lo+(hi-lo)*(z+1)/2)
            values=1-np.sqrt(points*points+c*c)
            result-=3/(np.pi*h)*normal*np.sum(w*values)*(hi-lo)/2
    return result
@lru_cache(None)
def rule(order):
    x,w=np.polynomial.legendre.leggauss(order)
    return (x+1)/2,w/2

def flat_oracle(distance,support,power,order=192):
    """Integrate T0/T1/T2 over the half-plane, without runtime primitives."""
    if distance>=support:return np.zeros(3)
    d=distance/support
    t,w=rule(order)
    # r=d+(1-d)t^2 removes the square-root endpoint singularity.
    r=d+(1-d)*t*t;dr=2*(1-d)*t
    root=t*np.sqrt((1-d)*(2*d+(1-d)*t*t));angle=np.arctan2(root,d)
    radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
    p=sum(c*r**j for j,c in enumerate(radial));dp=sum(j*c*r**(j-1) for j,c in enumerate(radial) if j)
    K=norm*(1-r)**(power-1)*((1-r)*dp-power*p)*r/(r*r+.0025)
    T0=np.dot(w,dr*K*2*angle*r)
    first=np.dot(w,dr*K*(-2*r*root))
    second=np.dot(w,dr*K*(r**3*angle+d*r*root))
    return np.array([T0/support**2,(d*T0+first)/support,(d*d*T0+2*d*first+second)])
def mesh_oracle(vertices,q,h,normal,power,order=96):
    v=(np.asarray(vertices,dtype=float)-q)/h;normal=np.asarray(normal);det=np.linalg.det((v[1:]-v[0]).T)
    orientation=np.sign(det);events=[-np.pi,np.pi]
    for a,b in zip(v,np.roll(v,-1,axis=0)):
        events.append(np.arctan2(a[1],a[0]));delta=b-a;length=np.linalg.norm(delta);t=delta/length
        foot=-a@t;distance=abs((t[0]*a[1]-t[1]*a[0]))
        if 0<foot<length:
            p=a+foot*t;events.append(np.arctan2(p[1],p[0]))
        if distance<1:
            root=np.sqrt(1-distance*distance)
            for z in (foot-root,foot+root):
                if 0<z<length:
                    p=a+z*t;events.append(np.arctan2(p[1],p[0]))
    from scipy.integrate import quad_vec
    events=sorted(events);z,w=np.polynomial.legendre.leggauss(order);total=np.zeros(3)
    def ray(theta):
        u=np.array([np.cos(theta),np.sin(theta)]);lower=0.;upper=1.
        for a,b in zip(v,np.roll(v,-1,axis=0)):
            t=b-a;c=orientation*(t[0]*a[1]-t[1]*a[0]);slope=orientation*(t[0]*u[1]-t[1]*u[0])
            if slope>0:lower=max(lower,c/slope)
            elif slope<0:upper=min(upper,c/slope)
            elif c>0:return np.zeros(3)
        if upper<=lower:return np.zeros(3)
        r=lower+(upper-lower)*(z+1)/2
        Q={4:-20,6:-56/3*(1+5*r),8:-22*(1+7*r+16*r*r)}[power]
        K=np.maximum(1-r,0)**(power-1)*r*r*Q/(r*r+.0025)
        measure=w*(upper-lower)/2*r
        return np.r_[np.sum(measure*K*r)*u/h,np.sum(measure*K*r*r)*(u@normal)**2]
    for left,right in zip(events,events[1:]):
        value,error=quad_vec(ray,left,right,epsabs=1e-13,epsrel=1e-13)
        assert error<1e-11
        total+=value
    return total
def fixtures(degree):
    controls = np.linspace(.3, 1.1, (degree+1)*(degree+2)//2)
    return [
        ('interior', [[0, 0], [.3, 0], [.06, .24]], [.12, .09], 1., controls),
        ('clipped', [[0, 0], [1.3, 0], [.2, 1.1]], [.2, .15], .8, controls),
        ('corner', [[0, 0], [0, -2], [2, 0]], [0, .65], 1., controls),
        ('contains_support', [[-3, -2], [3, -2], [0, 4]], [0, 0], 1., controls),
        ('disjoint', [[0, 0], [1, 0], [0, 1]], [3, 3], 1., controls),
        ('small', [[0, 0], [.03, 0], [.006, .024]], [.012, .009], 1., controls),
        ('thin_diagnostic', [[0, 0], [1, 0], [.2, .03]], [.4, .01], 1., controls),
    ]

reference=SimpleNamespace(fixtures=fixtures)


def polar_area_oracle(v,q,h,direction,half):
    from scipy.integrate import quad
    v=(v-q)/h;orientation=np.sign(np.linalg.det((v[1:]-v[0]).T))
    cross=lambda x,y:x[0]*y[1]-x[1]*y[0]
    angle=math.atan2(direction[1],direction[0]);lo=angle-half;hi=angle+half
    events=[lo,hi]
    def include(phi):
        for k in range(-2,3):
            if lo<phi+2*math.pi*k<hi:events.append(phi+2*math.pi*k)
    for a,b in zip(v,np.roll(v,-1,axis=0)):
        include(math.atan2(a[1],a[0]));edge=b-a
        roots=np.roots([edge@edge,2*(a@edge),a@a-1])
        for t in roots:
            if np.isreal(t) and 0<=float(t.real)<=1:
                point=a+float(t.real)*edge;include(math.atan2(point[1],point[0]))
    def radial(theta):
        direction=np.array([math.cos(theta),math.sin(theta)]);lower=0.;upper=1.
        for a,b in zip(v,np.roll(v,-1,axis=0)):
            slope=orientation*cross(b-a,direction);constant=orientation*cross(b-a,a)
            if slope>0:lower=max(lower,constant/slope)
            elif slope<0:upper=min(upper,constant/slope)
            elif constant>0:return 0.
        return max(0.,upper*upper-lower*lower)/2 if upper>=lower else 0.
    events=sorted(events)
    return h*h*sum(quad(radial,a,b,epsabs=2e-13,epsrel=2e-13)[0] for a,b in zip(events[:-1],events[1:]))


def tensile_oracle(v,q,h,power,order):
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
