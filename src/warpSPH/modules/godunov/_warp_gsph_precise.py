"""Certified 1D HOCT4/viscosity pair differential; literal primal is retained."""
from typing import Any
import warp as wp
from ._warp_inutsuka_precise import _states,_star
from ..compSPH._warp_precise_pair import keep_scalar,keep_vector,Vec1d

Vec9f=wp.types.vector(9,wp.float32)
Vec9d=wp.types.vector(9,wp.float64)


@wp.func
def _ratio(r: Any,kind: int):
    value=type(r)(0)
    code=int(0)
    if r>type(r)(0):
        code=1
        if kind==0:
            value=type(r)(4)*r/((type(r)(1)+r)*(type(r)(1)+r))
        else:
            a=wp.min(r,type(r)(1)/r)
            code+=2*int(r<type(r)(1)/r)
            value=a
            if kind==2:value=type(r)(2)*a/(type(r)(1)+a)
            elif kind==3:value=a*(type(r)(1)+a)/(type(r)(1)+a*a)
            elif kind==4:
                value=wp.min(type(r)(2)*a,type(r)(.5)*(type(r)(1)+a))
                code+=4*int(type(r)(2)*a<type(r)(.5)*(type(r)(1)+a))
            elif kind==5:
                value=wp.min(type(r)(2)*a,type(r)(1))
                code+=4*int(type(r)(2)*a<type(r)(1))
            elif kind>=6:value=type(r)(1.5)*a*(type(r)(1)+a)/(type(r)(1)+a+a*a)
            code+=8*int(value<type(r)(1))
            value=wp.min(value,type(r)(1))
    return value,code


@wp.func
def _phi(a: Any,b: Any,taper: Any,kind: int):
    ri=type(a)(1);rj=type(a)(1)
    code=int(wp.abs(b)>type(a)(1e-30))+2*int(wp.abs(a)>type(a)(1e-30))
    if wp.abs(b)>type(a)(1e-30):ri=a/b
    if wp.abs(a)>type(a)(1e-30):rj=b/a
    value,flag=_ratio(wp.min(ri,rj),kind)
    code+=4*int(ri<rj)+8*flag
    value=value*taper
    code+=256*int(value<type(a)(1))+512*int(wp.min(value,type(a)(1))>type(a)(0))
    return wp.max(wp.min(value,type(a)(1)),type(a)(0)),code


@wp.func
def _scalar(qi: Any,qj: Any,a: Any,b: Any,taper: Any,kind: int,wide: bool):
    phi,code=_phi(a,b,taper,kind)
    lo=wp.min(qi,qj);hi=wp.max(qi,qj)
    right=qi-type(qi)(.5)*phi*a;left=qj+type(qi)(.5)*phi*b
    code+=1024*int(qi<qj)+2048*int(qi>qj)+4096*int(right>lo)+8192*int(wp.max(right,lo)<hi)+16384*int(left>lo)+32768*int(wp.max(left,lo)<hi)
    contact=int(0)
    a0=right;b0=lo;a1=wp.max(right,lo);b1=hi;a2=left;b2=lo;a3=wp.max(left,lo);b3=hi
    e=type(qi)(4)*type(qi)(wp.float32(1.1920928955078125e-7))
    if (a0==b0 and not wide) or (wide and wp.abs(a0-b0)<=e*wp.max(wp.abs(a0),wp.abs(b0))):contact+=4096
    if (a1==b1 and not wide) or (wide and wp.abs(a1-b1)<=e*wp.max(wp.abs(a1),wp.abs(b1))):contact+=8192
    if (a2==b2 and not wide) or (wide and wp.abs(a2-b2)<=e*wp.max(wp.abs(a2),wp.abs(b2))):contact+=16384
    if (a3==b3 and not wide) or (wide and wp.abs(a3-b3)<=e*wp.max(wp.abs(a3),wp.abs(b3))):contact+=32768
    return wp.min(wp.max(right,lo),hi),wp.min(wp.max(left,lo),hi),code,contact


@wp.func
def _radial(q: Any,kernel: int):
    first=type(q)(0);second=type(q)(0);C=type(q)(2.0684349363)
    if kernel==35:
        if q<=type(q)(.214108111463):first=type(q)(-2.154228492776)
        else:
            first=-type(q)(4)*wp.pow(type(q)(1)-q,type(q)(3))-type(q)(12.8)*wp.pow(wp.max(type(q)(.75)-q,type(q)(0)),type(q)(3))+type(q)(75.2)*wp.pow(wp.max(type(q)(.5)-q,type(q)(0)),type(q)(3))
            second=type(q)(12)*(type(q)(1)-q)*(type(q)(1)-q)+type(q)(38.4)*wp.pow(wp.max(type(q)(.75)-q,type(q)(0)),type(q)(2))-type(q)(225.6)*wp.pow(wp.max(type(q)(.5)-q,type(q)(0)),type(q)(2))
    else:
        first=-type(q)(1.5)*q*q-type(q)(.5)/(q*q)+type(q)(2)*q
        second=type(q)(1)/(q*q*q)-type(q)(3)*q+type(q)(2)
        C=type(q)(2.387324146378430037)
    return first,second,C


@wp.func
def _gradient_value(x: Any,h: Any,kernel: int):
    r=wp.abs(x);answer=type(h)(0)
    if h>type(h)(0) and r<=h:
        first,second,C=_radial(r/h,kernel)
        answer=x/wp.max(r,type(h)(1e-7))*C*first/(h*h)
    return answer


@wp.func
def _gradient(x: wp.float64,h: wp.float64,kernel: int):
    return _gradient_value(x,h,kernel)


@wp.func_grad(_gradient)
def _adj_gradient(x: wp.float64,h: wp.float64,kernel: int,bar: wp.float64):
    r=wp.abs(x);eps=wp.float64(wp.float32(1e-7));q=r/h
    if h>wp.float64(0) and r<=h:
        first,second,C=_radial(q,kernel)
        A=x*x/(r*r+eps*eps*h*h)
        if q<eps:A=wp.float64(1)
        B=-x*x/(r*r*r+eps*eps*eps*h*h*h)+wp.float64(1)/(r+eps*eps*h)
        if q>=eps:
            e2h=eps*eps*h
            B=e2h*(eps*h*h-r*r)/((r*r*r+eps*eps*eps*h*h*h)*(r+e2h))
        mixed=q*second+wp.float64(2)*first
        if kernel==40:mixed=wp.float64(6)*q*(wp.float64(1)-q)
        wp.adjoint[x]+=bar*(A*C*second/(h*h*h)+B*C*first/(h*h))
        wp.adjoint[h]-=bar*x/wp.max(r,eps)*C*mixed/(h*h*h)


@wp.func
def _pair(q: Any,b: Any,x: Any,gamma: Any,params: Any,order: int,kernel: int,norm: Any,shadow: bool):
    hi=q[0];hj=b[0];r=wp.abs(x);n=x/(r+type(x)(1e-14)*hi)
    uj=(b[2]-q[2])*n
    ur=type(x)(0);ul=uj;rr=q[1];rl=b[1];pr=q[3];pl=b[3]
    cv=int(0);cr=int(0);cp=int(0);extra=int(0);nr=int(0);np=int(0)
    if order>=2:
        if params.stateLimiter==0:
            ei=wp.abs(x/hi);ej=wp.abs(x/hj);eta=wp.min(ei,ej);taper=type(x)(1)
            extra=int(ei<ej)+2*int(eta<type(x)(params.reconstructionEtaCrit))
            if eta<type(x)(params.reconstructionEtaCrit):
                z=(eta-type(x)(params.reconstructionEtaCrit))/type(x)(params.reconstructionEtaFold)
                taper=wp.exp(-z*z)
            phi,cv=_phi(q[4]*type(x)(.25)*x*x,b[4]*type(x)(.25)*x*x,taper,params.limiterType)
            ur=-type(x)(.5)*phi*q[4]*x*n
            ul=(b[2]-q[2]+type(x)(.5)*phi*b[4]*x)*n
            if params.riemannReconstruction:
                rr,rl,cr,nr=_scalar(q[1],b[1],q[5]*x,b[5]*x,taper,params.limiterType,shadow)
                pr,pl,cp,np=_scalar(q[3],b[3],q[6]*x,b[6]*x,taper,params.limiterType,shadow)
            extra+=4*int(rr<type(x)(0))
            if rr<type(x)(0):rr=q[1];rl=b[1];pr=q[3];pl=b[3]
        else:
            ur,ul,cv=_states(params.stateLimiter,type(x)(0),uj,n*q[4]*x,n*b[4]*x,type(x)(0))
            if params.riemannReconstruction:
                rr,rl,cr=_states(params.stateLimiter,q[1],b[1],q[5]*x,b[5]*x,type(x)(0))
                pr,pl,cp=_states(params.stateLimiter,q[3],b[3],q[6]*x,b[6]*x,type(x)(0))
            if params.shockSwitchC>0.0:
                ci=wp.sqrt(gamma*q[3]/q[1]);cj=wp.sqrt(gamma*b[3]/b[1])
                extra+=8*int(ci<cj)+16*int(type(x)(params.shockSwitchC)*uj>wp.min(ci,cj))
                if type(x)(params.shockSwitchC)*uj>wp.min(ci,cj):ur=type(x)(0);ul=uj;rr=q[1];rl=b[1];pr=q[3];pl=b[3]
    pressure,speed,cs=_star(params.riemannSolver,rl,ul,pl,rr,ur,pr,gamma)
    gi=_gradient_value(x,hi,kernel);gj=_gradient_value(x,hj,kernel)
    if shadow:
        gi=type(x)(_gradient(wp.float64(x),wp.float64(hi),kernel));gj=type(x)(_gradient(wp.float64(x),wp.float64(hj),kernel))
    force=norm*(gi/(q[1]*q[1])+gj/(b[1]*b[1]))
    a=-b[8]*pressure*force;w=-b[8]*pressure*(speed-q[7]*n)*n*force
    qi=r/hi;qj=r/hj
    kc=int(qi<=type(x)(.214108111463))+2*int(qi<=type(x)(.5))+4*int(qi<=type(x)(.75))+8*int(qi<=type(x)(1))+16*int(qj<=type(x)(.214108111463))+32*int(qj<=type(x)(.5))+64*int(qj<=type(x)(.75))+128*int(qj<=type(x)(1))
    return a,w,wp.vec4i(cv,cr,cp,cs),wp.vec4i(kc,extra,nr,np)
