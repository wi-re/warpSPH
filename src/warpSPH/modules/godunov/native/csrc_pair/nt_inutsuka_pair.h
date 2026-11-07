#pragma once
#include "nt_godunov.h"
namespace sph_native::frontend::godunov {
template<class T,int D>struct InutsukaParticle:GsphParticle<T,D>{T gaussian_h,grad_rho[D];};
template<class T,int D,class P>SPH_HD bool inutsuka_pair(const InutsukaParticle<T,D>& q,const InutsukaParticle<T,D>& b,const T (&dx)[D],T r2,const P& p,GsphPair<T,D>& out){
 using std::sqrt;using std::pow;using std::exp;
 if(r2==T(0))return false;
 const T r=sqrt(r2),hi=q.gaussian_h,hj=b.gaussian_h;
 auto gaussian_weight=[&](T h){const T H=T(1.4142135623730951)*h;return pow(T(3.141592653589793)*H*H,-T(.5)*T(D))*exp(-r2/(H*H));};
 const T wi=r2<T(18)*hi*hi?gaussian_weight(hi):T(0),wj=r2<T(18)*hj*hj?gaussian_weight(hj):T(0);
 if(wi+wj<=T(0))return false;
 T n[D],uJ(0),energy(0),dot_i(0),dot_j(0);
 for(int d=0;d<D;++d){n[d]=dx[d]/(r+T(1e-14)*q.h);uJ+=(b.velocity[d]-q.velocity[d])*n[d];if(p.centred&&p.half_dt>0)energy+=(T(p.half_dt)*q.acceleration[d])*n[d];dot_i+=n[d]*q.grad_rho[d];dot_j+=n[d]*b.grad_rho[d];}
 const T vi=T(1)/q.rho,vj=T(1)/b.rho,di=-dot_i*vi*vi,dj=-dot_j*vj*vj;
 T vi2,vj2,si,sj;volumes(vi,vj,di,dj,r,hi,p.cubic,vi2,si);volumes(vi,vj,di,dj,r,hj,p.cubic,vj2,sj);
 T star=T(.5)*(si+sj);if(p.clamp)star=riemann::max(riemann::min(star,T(.5)*r),-T(.5)*r);
 T right(0),left=uJ,rhoR=q.rho,rhoL=b.rho,PR=q.pressure,PL=b.pressure;
 if(p.order>=2){T dui(0),duj(0),dri(0),drj(0),dpi(0),dpj(0);
  for(int d=0;d<D;++d){T ji(0),jj(0);for(int k=0;k<D;++k){ji+=q.jacobian[d*D+k]*dx[k];jj+=b.jacobian[d*D+k]*dx[k];}dui+=n[d]*ji;duj+=n[d]*jj;dri+=q.grad[d]*dx[d];drj+=b.grad[d]*dx[d];dpi+=q.grad[D+d]*dx[d];dpj+=b.grad[D+d]*dx[d];}
  reconstruction::states(p.state_limiter,T(0),uJ,dui,duj,star/r,right,left);reconstruction::states(p.state_limiter,q.rho,b.rho,dri,drj,star/r,rhoR,rhoL);reconstruction::states(p.state_limiter,q.pressure,b.pressure,dpi,dpj,star/r,PR,PL);
  if(p.shock>0&&T(p.shock)*uJ>riemann::min(sqrt(T(p.gamma)*q.pressure/q.rho),sqrt(T(p.gamma)*b.pressure/b.rho))){right=T(0);left=uJ;rhoR=q.rho;rhoL=b.rho;PR=q.pressure;PL=b.pressure;}
 }
 const auto riemann_state=riemann::star(p.solver,rhoL,left,PL,rhoR,right,PR,T(p.gamma));
 const T kernel_i=(b.mass*wi)*(vi2/hi),kernel_j=(b.mass*wj)*(vj2/hj);
 for(int d=0;d<D;++d)out.acceleration[d]=riemann_state.pressure*(kernel_i*(dx[d]/hi)+kernel_j*(dx[d]/hj));
 out.work=riemann_state.pressure*(riemann_state.velocity-energy)*(kernel_i*(r/hi)+kernel_j*(r/hj));return true;
}
}
