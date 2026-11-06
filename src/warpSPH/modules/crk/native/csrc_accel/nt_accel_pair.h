#pragma once
#include "modules/reconstruction/native/csrc_pair/nt_velocity.h"
#include "kernels/regularization.h"
#include "nt_accel_types.h"
#include <cmath>

namespace sph_native::frontend::crk_force {
// AD overloads are found by argument-dependent lookup; ordinary calls retain
// the original scalar arithmetic and core kernel/correction implementation.
using std::abs;using std::sqrt;using std::exp;using std::pow;using std::isfinite;using std::isnan;
template <class T> SPH_HD T minimum(T a,T b){return isnan(a)?b:isnan(b)?a:a<b?a:b;}
template <class T> SPH_HD T maximum(T a,T b){return isnan(a)?b:isnan(b)?a:a>b?a:b;}
template <class T> SPH_HD T limiter(T x,int type) {
    if(x<=T(0)) return T(0);
    if(type==0) {const T v=T(2)/(T(1)+x);return x*v*v;}
    const T r=minimum(x,T(1)/x);
    T p;
    switch(type) {
    case 1:p=r;break;
    case 2:p=T(2)*r/(T(1)+r);break;
    case 3:p=r*(T(1)+r)/(T(1)+r*r);break;
    case 4:p=minimum(T(2)*r,T(.5)*(T(1)+r));break;
    case 5:p=minimum(T(2)*r,T(1));break;
    default:p=T(1.5)*r*(T(1)+r)/(T(1)+r+r*r);
    }
    return minimum(p,T(1));
}
// Preserve the Pi-convention evaluation, including its near-coincident factors.
// Both one-sided Q values consume this same formula in force and work passes.
template <class T> SPH_HD T frontiere_q(T radius,T ux,T support,T rho,T rhoj,
        T cs,T alpha,T query_support,T scale,const Parameters& p) {
    const T h=support/scale;
    const T denom=radius*radius+T(.01)*h*h;
    const T mu=h*ux/denom;
    const T linear=alpha*T(p.linear);
    T quadratic=T(p.quadratic);
    if(!p.fixed_beta) {quadratic*=alpha;if(p.scale_beta)quadratic*=linear;}
    T val=T(0);
    if(ux<=T(0))val=rhoj/rho*(linear*cs-quadratic*mu)*(radius*h/denom);
    const T w=ux/(radius+T(1e-14)*query_support);
    return -rho*rho/rhoj*val*w;
}
template <class T,int D> struct Pair { T pressure[D],viscosity[D],heating=T(0); };
template <class T,int D,class F>
SPH_HD Pair<T,D> pair(const F& f,const Particle<T,D>& q,const Particle<T,D>& r) {
    const auto& p=f.parameters;
    T dx[D],reverse[D];
    const T radius=f.displacement(q.x,r.x,dx);
    const T reverse_radius=f.displacement(r.x,q.x,reverse);
    T ci[D]={},cj[D]={},gi=T(0),gj=T(0);
    // Quadratic forms use half-displacements, as in the Warp limiter.
    for(int d=0;d<D;++d) {
        for(int c=0;c<D;++c) {
            ci[d]+=q.jacobian[d*D+c]*(T(.5)*dx[c]);
            cj[d]+=r.jacobian[d*D+c]*(T(.5)*dx[c]);
        }
        gi+=ci[d]*(T(.5)*dx[d]);gj+=cj[d]*(T(.5)*dx[d]);
    }
    T phi=T(0);
    if(p.van_leer) {
        const T ri=abs(gj)>T(1e-30)?gi/gj:T(1);
        const T rj=abs(gi)>T(1e-30)?gj/gi:T(1);
        phi=limiter(minimum(ri,rj),p.limiter);
        if(p.taper) {
            T ei=T(0),ej=T(0);
            for(int d=0;d<D;++d){ei+=(dx[d]/q.h)*(dx[d]/q.h);ej+=(dx[d]/r.h)*(dx[d]/r.h);}
            const T eta=minimum(sqrt(ei),sqrt(ej));
            if(eta<T(p.eta_crit)) {const T z=(eta-T(p.eta_crit))/T(p.eta_fold);phi*=exp(-z*z);}
        }
    }
    if(p.force_off)phi=T(0);
    if(p.force_on)phi=T(1);
    phi=maximum(minimum(phi,T(1)),T(0));
    T ux=T(0),raw_ux=T(0);
    for(int d=0;d<D;++d) {
        // Use the same sampled-jump arithmetic in force and compatible work.
        T qi=T(0),rj=T(0);
        for(int c=0;c<D;++c){qi+=q.jacobian[d*D+c]*dx[c];rj+=r.jacobian[d*D+c]*dx[c];}
        ux+=reconstruction::midpoint_velocity_jump(q.velocity[d],r.velocity[d],qi,rj,phi)*dx[d];
        raw_ux+=(q.velocity[d]-r.velocity[d])*dx[d];
    }
    if(p.monotone_velocity) {
        // Clamp the dot product directly: equivalent to the normal-jump
        // projection, without introducing another normalization round trip.
        // Non-finite inputs must remain visible to the caller's guards.
        if(isfinite(ux)&&isfinite(raw_ux))
            ux=minimum(maximum(ux,minimum(raw_ux,T(0))),maximum(raw_ux,T(0)));
        else ux+=raw_ux;
    }
    T gradient_i[D],gradient_j[D];
    // Opposite supports and independently wrapped displacements are intentional.
    f.gradient(q.correction,dx,radius,r.h,gradient_i);
    f.gradient(r.correction,reverse,reverse_radius,q.h,gradient_j);
    T gradient[D];
    for(int d=0;d<D;++d) gradient_j[d]=-gradient_j[d];
    if(f.has_renorm()) {
        for(int d=0;d<D;++d) {
            T li=T(0),lj=T(0);
            for(int c=0;c<D;++c) {
                const T v=f.renorm(q.index,d*D+c);li+=v*gradient_i[c];lj+=v*gradient_j[c];
            }
            gradient[d]=T(.5)*(li+lj);
        }
    } else for(int d=0;d<D;++d)gradient[d]=T(.5)*(gradient_i[d]+gradient_j[d]);
    const T scale=p.scale>0?T(p.scale):T(f.scale());
    const T Qi=frontiere_q(radius,ux,q.h,q.rho,r.rho,q.cs,q.alpha,q.h,scale,p);
    const T Qj=frontiere_q(radius,ux,r.h,r.rho,r.rho,r.cs,r.alpha,q.h,scale,p);
    T weight=q.volume*r.volume;
    if(p.mean_volume)weight=T(.25)*(q.volume+r.volume)*(q.volume+r.volume);
    Pair<T,D> result{};
    T dot=T(0);
    for(int d=0;d<D;++d) {
        result.pressure[d]=-(q.pressure+r.pressure)*gradient[d]*weight/q.mass;
        result.viscosity[d]=-(Qi+Qj)*gradient[d]*weight/q.mass;
        dot+=(q.velocity[d]-r.velocity[d])*gradient[d];
    }
    if(p.heating)result.heating=r.pressure*dot*weight/q.mass+
        (p.one_sided?Qj:T(.5)*(Qi+Qj))*dot*weight/q.mass;
    return result;
}
template <class T> SPH_HD T entropy_fraction(T Pi,T rhoi,T gi,T Pj,T rhoj,T gj,T work) {
    if(gi!=gj)return T(.5);
    const T si=Pi/pow(rhoi,gi),sj=Pj/pow(rhoj,gj);
    const T lo=minimum(abs(si),abs(sj)),hi=maximum(abs(si),abs(sj));
    const bool low=(work>=T(0)&&si>=sj)||(work<T(0)&&si<sj);
    const bool high=(work>=T(0)&&si<sj)||(work<T(0)&&si>=sj);
    T fraction=T(.5);
    if(abs(si-sj)!=T(0)) {
        if(low)fraction=lo/(lo+hi+T(1e-14));
        else if(high)fraction=hi/(lo+hi+T(1e-14));
    }
    return maximum(T(0),minimum(T(1),fraction));
}
} // namespace sph_native::frontend::crk_force
