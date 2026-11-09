#pragma once
#include "modules/riemann/native/csrc_star/nt_star.h"
#include <limits>

template<class T> SPH_HD int acoustic_cases(){
 using namespace sph_native;
 using F=pair_ad::Number<T,false,768>;using R=pair_ad::Number<T,true,768>;
 const T scales[]={T(1e-25),T(1e-22),T(1),T(1e20),T(1e38)};
 const double tolerance=sizeof(T)==sizeof(float)?4e-5:5e-10;
 for(T scale:scales)for(int unequal=0;unequal<2;++unequal){
  const T input[]={unequal?T(.2):T(0),scale,unequal?T(-.15):T(0),unequal?T(.75)*scale:scale,T(.8)*scale,T(1.2)*scale};
  const T direction[]={T(.1),T(.1)*scale,T(-.2),T(.2)*scale,T(-.15)*scale,T(.3)*scale};
  const T seed[]={T(1)/scale,T(.3)};
  const double u=input[0],p=input[1],v=input[2],q=input[3],l=input[4],r=input[5],den=l+r;
  const double pressure=(r*p+l*q+l*r*(u-v))/den,velocity=(l*u+r*v+p-q)/den;
  const double dp[]={l*r/den,r/den,-l*r/den,l/den,(q+r*(u-v)-pressure)/den,(p+l*(u-v)-pressure)/den};
  const double dv[]={l/den,1/den,r/den,-1/den,(u-velocity)/den,(v-velocity)/den};
  F x[6];for(int k=0;k<6;++k)x[k]=F::leaf(input[k],direction[k],nullptr,k,0,true);
  const auto j=frontend::riemann::acoustic(x[0],x[1],x[2],x[3],x[4],x[5]);
  double jp=0,jv=0;for(int k=0;k<6;++k){jp+=dp[k]*double(direction[k]);jv+=dv[k]*double(direction[k]);}
  const double actual[]={double(j.pressure.v)/double(scale),double(j.velocity.v),double(j.pressure.d)/double(scale),double(j.velocity.d)};
  const double expected[]={pressure/double(scale),velocity,jp/double(scale),jv};
  for(int k=0;k<4;++k)if(!std::isfinite(actual[k])||std::abs(actual[k]-expected[k])>tolerance*(1+std::abs(expected[k])))return 1;
  pair_ad::Trace<T,768> trace;R y[6];for(int k=0;k<6;++k)y[k]=R::leaf(input[k],T(0),&trace,k,0,true);
  const auto z=frontend::riemann::acoustic(y[0],y[1],y[2],y[3],y[4],y[5]);z.pressure.seed(seed[0]);z.velocity.seed(seed[1]);trace.reverse();
  for(int k=0;k<6;++k){const double unit=k==0||k==2?1.:double(scale),a=double(trace.nodes[y[k].node].bar)*unit,b=(dp[k]*double(seed[0])+dv[k]*double(seed[1]))*unit;
   if(!std::isfinite(a)||std::abs(a-b)>tolerance*(1+std::abs(b)))return 2;}
  for(int solver=0;solver<2;++solver){
   const auto s=frontend::riemann::star(solver,scale,T(0),scale,scale,T(0),scale,T(1.4));
   if(!std::isfinite(s.pressure)||std::abs(double(s.pressure)/double(scale)-1)>tolerance||s.velocity!=T(0))return 3;
  }
 }
 return 0;
}
