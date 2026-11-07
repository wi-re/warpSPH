#pragma once
#include "modules/reconstruction/native/csrc_pair/nt_limiter.h"
#include "modules/reconstruction/native/csrc_pair/nt_states.h"
#include "modules/riemann/native/csrc_star/nt_star.h"
#include "kernels/warp_derivatives.h"
namespace sph_native::frontend::godunov {
// Preserve the reference gradient value as well as its custom derivative.
// A near-origin spline's subtracted powers can round differently from the
// smooth native radial expansion; star-work normal derivatives observe it.
template<class T,int D>SPH_HD void gsph_gradient(const T (&dx)[D],T radius,T h,int kernel,T norm,T (&out)[D]){
 for(int d=0;d<D;++d)out[d]=T(0);if(h<=T(0)||radius>h)return;
 const auto f=radial_shape<T,D>(radius/h,kernel);const T first=warp_compat::gradient_shape_derivative<T,D>(radius/h,kernel,f.d1);
 const T weight=first*(normalization<T,D>(kernel)/power<T,D>(h,D+1));const T eps=sizeof(T)==4?T(1e-7):T(1e-15),den=radius>eps?radius:eps;
 for(int d=0;d<D;++d)out[d]=norm*(dx[d]/den*weight);
}
template<class T,int D>struct GsphParticle {T h,mass,rho,pressure,velocity[D],jacobian[D*D],grad[2*D],acceleration[D];};
template<class T,int D>struct GsphPair {T acceleration[D]={},work=T(0);};
template<class T,int D>SPH_HD void scalar_states(T si,T sj,const T* gi,const T* gj,const T (&dx)[D],T taper,int limiter,T& right,T& left){
 using std::abs;T a(0),b(0);for(int d=0;d<D;++d){a+=gi[d]*dx[d];b+=gj[d]*dx[d];}
 const T ri=abs(b)>T(1e-30)?a/b:T(1),rj=abs(a)>T(1e-30)?b/a:T(1);
 const T phi=riemann::max(riemann::min(crk_force::limiter(riemann::min(ri,rj),limiter)*taper,T(1)),T(0));
 const T lo=riemann::min(si,sj),hi=riemann::max(si,sj);right=riemann::min(riemann::max(si-T(.5)*phi*a,lo),hi);left=riemann::min(riemann::max(sj+T(.5)*phi*b,lo),hi);
}
// Shared ordinary/AD equation. Gradient callback owns Warp's radial primitive
// derivative, including its normalization floor, instead of differentiating a
// numerically regularized native radial coefficient.
template<class T,int D,class P,class Gradient>SPH_HD GsphPair<T,D> gsph_pair(const GsphParticle<T,D>& q,const GsphParticle<T,D>& r,const T (&dx)[D],T radius,const P& p,const Gradient& gradient){
 using std::sqrt;T n[D],uj(0),energy(0);for(int d=0;d<D;++d){n[d]=dx[d]/(radius+T(1e-14)*q.h);uj+=(r.velocity[d]-q.velocity[d])*n[d];if(p.centred&&p.half_dt>0)energy+=T(p.half_dt)*q.acceleration[d]*n[d];}
 T right(0),left=uj,rhoR=q.rho,rhoL=r.rho,PR=q.pressure,PL=r.pressure;
 if(p.order>=2){
  if(p.state_limiter==0){const T phi=reconstruction::pair_phi<T,D>(q.jacobian,r.jacobian,dx,q.h,r.h,T(p.eta_crit),T(p.eta_fold),p.ratio_limiter);right=left=T(0);
   for(int d=0;d<D;++d){T ji(0),jj(0);for(int c=0;c<D;++c){ji+=q.jacobian[d*D+c]*dx[c];jj+=r.jacobian[d*D+c]*dx[c];}right-=T(.5)*phi*ji*n[d];left+=((r.velocity[d]-q.velocity[d])+T(.5)*phi*jj)*n[d];}
   if(p.reconstruct){const T taper=reconstruction::close_pair_taper(dx,q.h,r.h,T(p.eta_crit),T(p.eta_fold));scalar_states<T,D>(q.rho,r.rho,q.grad,r.grad,dx,taper,p.ratio_limiter,rhoR,rhoL);scalar_states<T,D>(q.pressure,r.pressure,q.grad+D,r.grad+D,dx,taper,p.ratio_limiter,PR,PL);}
   if(rhoR<T(0)){rhoR=q.rho;rhoL=r.rho;PR=q.pressure;PL=r.pressure;}
  }else{T dui(0),duj(0),dri(0),drj(0),dpi(0),dpj(0);for(int d=0;d<D;++d){T ji(0),jj(0);for(int c=0;c<D;++c){ji+=q.jacobian[d*D+c]*dx[c];jj+=r.jacobian[d*D+c]*dx[c];}dui+=n[d]*ji;duj+=n[d]*jj;if(p.reconstruct){dri+=q.grad[d]*dx[d];drj+=r.grad[d]*dx[d];dpi+=q.grad[D+d]*dx[d];dpj+=r.grad[D+d]*dx[d];}}
   reconstruction::states(p.state_limiter,T(0),uj,dui,duj,T(0),right,left);if(p.reconstruct){reconstruction::states(p.state_limiter,q.rho,r.rho,dri,drj,T(0),rhoR,rhoL);reconstruction::states(p.state_limiter,q.pressure,r.pressure,dpi,dpj,T(0),PR,PL);}
   if(p.shock>0&&T(p.shock)*uj>riemann::min(sqrt(T(p.gamma)*q.pressure/q.rho),sqrt(T(p.gamma)*r.pressure/r.rho))){right=T(0);left=uj;rhoR=q.rho;rhoL=r.rho;PR=q.pressure;PL=r.pressure;}
  }
 }
 const auto star=riemann::star(p.solver,rhoL,left,PL,rhoR,right,PR,T(p.gamma));T gi[D],gj[D];gradient(dx,radius,q.h,gi);gradient(dx,radius,r.h,gj);
 GsphPair<T,D> out;T dot(0);for(int d=0;d<D;++d){const T force=gi[d]/(q.rho*q.rho)+gj[d]/(r.rho*r.rho);out.acceleration[d]-=r.mass*star.pressure*force;dot+=n[d]*force;}out.work-=r.mass*star.pressure*(star.velocity-energy)*dot;return out;
}
}
