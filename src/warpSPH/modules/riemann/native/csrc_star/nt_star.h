#pragma once
#include "config.h"
#include <cmath>
#include <limits>
#include <type_traits>
#include "math/pair_ad.h"
namespace sph_native::frontend::riemann {
using std::sqrt;using std::pow;
template<class T> SPH_HD T min(T a,T b){return a<b?a:b;}
template<class T> SPH_HD T max(T a,T b){return a>b?a:b;}
template<class T>struct Star{T pressure,velocity;};
template<class T>SPH_HD T acoustic_scalar(T x){return x;}
template<class T,bool R,int C>SPH_HD T acoustic_scalar(pair_ad::Number<T,R,C> x){return x.v;}
template<class T>SPH_HD Star<T> acoustic(T ul,T pl,T ur,T pr,T zl,T zr){
 using V=decltype(acoustic_scalar(zl));
 if constexpr(std::is_same_v<V,float>){
  const V l=acoustic_scalar(zl),r=acoustic_scalar(zr),p=acoustic_scalar(pl),q=acoustic_scalar(pr),u=acoustic_scalar(ul),v=acoustic_scalar(ur);
  const auto unsafe=[](V a,V b){const V product=a*b;return !std::isfinite(product)||(a!=V(0)&&b!=V(0)&&std::abs(product)<std::numeric_limits<V>::min());};
  if(l>V(0)&&r>V(0)&&p>=V(0)&&q>=V(0)&&std::isfinite(l)&&std::isfinite(r)&&std::isfinite(p)&&std::isfinite(q)&&std::isfinite(u)&&std::isfinite(v)&&
     (unsafe(r,p)||unsafe(l,q)||unsafe(l,r)||unsafe(l*r,u-v)||unsafe(l,u)||unsafe(r,v)||!std::isfinite(l+r)||!std::isfinite(r*p+l*q+l*r*(u-v))||!std::isfinite(l*u+r*v+p-q))){
   // A fixed normalization constant leaves the exact function and its derivatives unchanged.
   const T scale(l>r?l:r),left=zl/scale,right=zr/scale,den=left+right,wl=left/den,wr=right/den,h=zl*wr;
   const T pressure_velocity=std::isfinite(u-v)?h*(ul-ur):h*ul-h*ur;
   const T pressure_jump=std::isfinite(p-q)?((pl-pr)/den)/scale:((pl/den)/scale-(pr/den)/scale);
   return {wr*pl+wl*pr+pressure_velocity,wl*ul+wr*ur+pressure_jump};
  }
 }
 return {(zr*pl+zl*pr+zl*zr*(ul-ur))/(zl+zr),(zl*ul+zr*ur+pl-pr)/(zl+zr)};
}
template<class T>SPH_HD T pvrs(T rl,T ul,T pl,T al,T rr,T ur,T pr,T ar){return T(.5)*(pl+pr)-T(.125)*(ur-ul)*(rl+rr)*(al+ar);}
template<class T>SPH_HD Star<T> trrs(T ul,T pl,T al,T ur,T pr,T ar,T gamma){
 const T z=(gamma-T(1))/(T(2)*gamma),ratio=pow(pl/pr,z);
 const T num=al+ar-T(.5)*(gamma-T(1))*(ur-ul),den=al/pow(pl,z)+ar/pow(pr,z);
 return {pow(max(num,T(1e-30))/den,T(1)/z),(ratio*ul/al+ur/ar+T(2)*(ratio-T(1))/(gamma-T(1)))/(ratio/al+T(1)/ar)};
}
template<class T>SPH_HD Star<T> tsrs(T rl,T ul,T pl,T rr,T ur,T pr,T gamma,T p0){
 const T gp=gamma+T(1),gm=gamma-T(1);
 const T gl=sqrt(min(T(2)/(gp*rl)/(p0+gm/gp*pl),T(1e30))),gr=sqrt(min(T(2)/(gp*rr)/(p0+gm/gp*pr),T(1e30)));
 const T ps=(gl*pl+gr*pr-(ur-ul))/(gl+gr);
 return {ps,T(.5)*(ul+ur)+T(.5)*((ps-pr)*gr-(ps-pl)*gl)};
}
template<class T>SPH_HD Star<T> star(int solver,T rl,T ul,T pl,T rr,T ur,T pr,T gamma){
 rl=max(rl,T(1e-30));rr=max(rr,T(1e-30));pl=max(pl,T(1e-30));pr=max(pr,T(1e-30));
 const T al=sqrt(gamma*pl/rl),ar=sqrt(gamma*pr/rr),pv=pvrs(rl,ul,pl,al,rr,ur,pr,ar);
 Star<T> out{};
 if(solver==0)out=acoustic(ul,pl,ur,pr,rl*al,rr*ar);
 else if(solver==1)out=acoustic(ul,pl,ur,pr,T(.25)*(rl+rr)*(al+ar),T(.25)*(rl+rr)*(al+ar));
 else if(solver==2)out=trrs(ul,pl,al,ur,pr,ar,gamma);
 else if(solver==3)out=tsrs(rl,ul,pl,rr,ur,pr,gamma,max(pv,T(0)));
 else if(solver==4){
  if(max(pl,pr)/min(pl,pr)<=T(2)&&pv>=min(pl,pr)&&pv<=max(pl,pr))out=acoustic(ul,pl,ur,pr,T(.25)*(rl+rr)*(al+ar),T(.25)*(rl+rr)*(al+ar));
  else if(pv<min(pl,pr))out=trrs(ul,pl,al,ur,pr,ar,gamma);
  else out=tsrs(rl,ul,pl,rr,ur,pr,gamma,max(pv,T(0)));
 }else{
  const T pe=max(pv,T(0)),k=(gamma+T(1))/(T(2)*gamma);
  const T ql=pe>pl?sqrt(T(1)+k*(pe/pl-T(1))):T(1),qr=pe>pr?sqrt(T(1)+k*(pe/pr-T(1))):T(1);
  const T sl=ul-al*ql,sr=ur+ar*qr;
  // Floors can make a finite wave offset smaller than one velocity ulp.
  // Keep ordinary arithmetic verbatim; recover the known offset only when
  // a pressure floor is active or forming SL/SR rounded it away.
  const T dl=(pl==T(1e-30)||sl==ul)&&al*ql>T(0)?-al*ql:sl-ul;
  const T dr=(pr==T(1e-30)||sr==ur)&&ar*qr>T(0)? ar*qr:sr-ur;
  if((pl==T(1e-30)||sl==ul)||(pr==T(1e-30)||sr==ur)){
   // Work in the left velocity frame in this bounded floor/rounded-offset
   // regime; a large common velocity must not destroy coefficient products.
   const T relative=(pr-pl+rr*dr*(ul-ur))/(rl*dl-rr*dr);
   out={pl+rl*dl*relative,ul+relative};
  }else{
   const T speed=(pr-pl+rl*ul*dl-rr*ur*dr)/(rl*dl-rr*dr);
   out={pl+rl*dl*(speed-ul),speed};
  }
 }
 out.pressure=max(out.pressure,T(0));return out;
}
}
