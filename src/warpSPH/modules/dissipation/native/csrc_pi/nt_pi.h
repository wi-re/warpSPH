#pragma once
#include "kernels/kernel.h"
#include "modules/riemann/native/csrc_star/nt_star.h"
namespace sph_native::frontend::dissipation {
struct Parameters{double cs,linear,quadratic,conduction_linear,conduction_quadratic;int term,conduction_term,beta_mode,solver;bool scale_beta,monaghan,correct_xi;};
template<class T>struct Coefficients{T linear,quadratic;};
template<class T>SPH_HD Coefficients<T> coefficients(T alpha,T linear,T quadratic,const Parameters& p){
 T l=alpha*linear,q=quadratic;if(p.beta_mode!=1){q=alpha*quadratic;if(p.scale_beta)q*=l;}return {l,q};
}
template<class T>struct Pair{T radius,ux,hi,hj,rhoi,rhoj,ci,cj,ai,aj,Pi,Pj,scale,xi;int dim;bool pressure;};
template<class T>SPH_HD T pi(const Pair<T>& a,const Parameters& p,bool use_j=false,bool thermal=false,
 T rho_rec_i=T(-1),T rho_rec_j=T(-1),T p_rec_i=T(-1),T p_rec_j=T(-1)){
 using riemann::min;using riemann::max;
 const T h=T(.5)*(a.hi+a.hj),rho=T(.5)*(a.rhoi+a.rhoj),c=T(.5)*(a.ci+a.cj);
 const T l0=thermal?T(p.conduction_linear):T(p.linear),q0=thermal?T(p.conduction_quadratic):T(p.quadratic);
 const auto co=coefficients(T(.5)*(a.ai+a.aj),l0,q0,p);
 const T w=a.ux/(a.radius+T(1e-14)*h),scale=h/a.xi/(a.radius+T(1e-14)*h),mu=w*scale;
 const T ownrho=use_j?a.rhoj:a.rhoi,ownh=use_j?a.hj:a.hi,ownc=use_j?a.cj:a.ci;
 const int term=thermal?p.conduction_term:p.term;
 T signal=T(0),factor=T(1),density=rho,K=T(1),value=T(0);
 switch(term){
 case 0:case 10:signal=co.linear*c-co.quadratic*mu;factor=scale;break;
 case 1:signal=co.linear*c;factor=scale;break;
 case 2:{
  const T f=T(1)/(T(2)*(T(a.dim)+T(2)));
  const T mi=f*a.ai*l0*a.hi*a.ci*a.rhoi/a.xi,mj=f*a.aj*l0*a.hj*a.cj*a.rhoj/a.xi;
  density=ownrho;signal=T(19.8)*mi*mj/(a.rhoi*a.rhoj*(mi+mj))/(a.radius+T(1e-14)*ownh)*density;break;}
 case 3:signal=co.linear*ownc-co.quadratic*mu;factor=scale;break;
 case 4:case 7:signal=co.linear*c-co.quadratic*w;break;
 case 5:signal=std::sqrt(a.ci*a.ci+co.quadratic*w*w)+std::sqrt(a.cj*a.cj+co.quadratic*w*w)-w;break;
 case 6:signal=co.linear*c-T(3)/T(4)*co.quadratic*w;break;
 case 8:signal=co.linear*c-co.quadratic/T(2)*w;break;
 case 9:{const T pi=a.pressure?a.Pi:a.rhoi*a.ci*a.ci,pj=a.pressure?a.Pj:a.rhoj*a.cj*a.cj;
  signal=co.linear*std::sqrt(std::abs(pi-pj)/(rho+T(1e-14)*h));break;}
 case 11:signal=co.linear*c-co.quadratic*mu;factor=scale;density=ownrho;break;
 case 12:{
  const T hh=ownh/a.scale,den=a.radius*a.radius+T(.01)*hh*hh;
  const auto own=coefficients(use_j?a.aj:a.ai,l0,q0,p);
  if(a.ux<=T(0)){signal=own.linear*ownc-own.quadratic*(hh*a.ux/den);factor=a.radius*hh/den;density=ownrho;}break;}
 case 13:{
  T pi=a.Pi,pj=a.Pj,gamma=T(5.0/3.0);
  if(a.pressure)gamma=min(max((a.rhoi*a.ci*a.ci+a.rhoj*a.cj*a.cj)/(pi+pj+T(1e-30)),T(1.0001)),T(3));
  else{pi=a.rhoi*a.ci*a.ci/gamma;pj=a.rhoj*a.cj*a.cj/gamma;}
  const bool rec=rho_rec_i>=T(0);
  const T rl=rec?rho_rec_j:a.rhoj,rr=rec?rho_rec_i:a.rhoi,pl=rec?p_rec_j:pj,pr=rec?p_rec_i:pi;
  const auto star=riemann::star(p.solver,rl,T(0),pl,rr,w,pr,gamma),rest=riemann::star(p.solver,rl,T(0),pl,rr,T(0),pr,gamma);
  value=co.linear*a.rhoj*(T(1)/(a.rhoi*a.rhoi)+T(1)/(a.rhoj*a.rhoj))*(star.pressure-rest.pressure)/(std::abs(w)+T(1e-12)*c+T(1e-20));
  if(p.monaghan&&!thermal&&a.ux>T(0))value=T(0);return value;}
 case 14:{const T pi=a.pressure?a.Pi:a.rhoi*a.ci*a.ci,pj=a.pressure?a.Pj:a.rhoj*a.cj*a.cj;
  signal=co.linear*max(T(0),a.ci+a.cj-T(3)*w)*(pi+pj>T(0)?std::abs(pi-pj)/(pi+pj):T(0));K=T(2);break;}
 default:return T(0);
 }
 value=a.rhoj*K/density*signal*factor;
 if(p.monaghan&&!thermal&&a.ux>T(0))value=T(0);return value;
}
}
