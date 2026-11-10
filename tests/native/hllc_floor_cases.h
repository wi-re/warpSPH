#pragma once
#include "modules/riemann/native/csrc_star/nt_star.h"
#include <cmath>
// Both pressures are on the declared constant floor and the waves expand.
// HLLC's contact speed reduces independently to impedance-weighted velocity.
template<class T> int hllc_floor_cases(){
 using namespace sph_native;
 using S=pair_ad::Number<T,true,256>;
 for(T shift:{T(.3),T(8),T(1000)}){
  pair_ad::Trace<T,256> trace;
  const T input[6]={T(.7),shift,T(-.01),T(1.3),shift+T(.25),T(-.02)};
  S x[6];for(int k=0;k<6;++k)x[k]=S::leaf(input[k],T(0),&trace,k,0,true);
  const auto out=frontend::riemann::star(5,x[0],x[1],x[2],x[3],x[4],x[5],S(T(1.4)));
  const double zl=std::sqrt(double(input[0])),zr=std::sqrt(double(input[3])),den=zl+zr;
  const double speed=(zl*double(input[1])+zr*double(input[4]))/den;
  const double exact[6]={zl*(double(input[1])-speed)/(2*double(input[0])*den),zl/den,0,zr*(double(input[4])-speed)/(2*double(input[3])*den),zr/den,0};
  const double tol=sizeof(T)==4?4e-5:5e-10;
  if(!std::isfinite(out.velocity.v)||out.pressure.v!=T(0)||std::abs(double(out.velocity.v)-speed)>tol*(1+std::abs(speed)))return 1;
  out.pressure.seed(T(.37));out.velocity.seed(T(1));trace.reverse();
  for(int k=0;k<trace.inputs;++k){const auto leaf=trace.leaves[k];double bar=trace.nodes[leaf.node].bar;if(!std::isfinite(bar)||std::abs(bar-exact[leaf.slot])>tol*(1+std::abs(exact[leaf.slot])))return 2;}
 }
 return 0;
}
