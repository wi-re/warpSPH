#pragma once
#include "math/pair_ad.h"
#include "modules/crk/native/csrc_accel/nt_accel_pair.h"
namespace sph_native::frontend::reconstruction {
// One algebra for ordinary native consumers and fixed-branch AD products.
// Unqualified calls admit the core's pair-local scalar AD overloads.
using std::abs;using std::sqrt;using std::exp;using std::pow;
template<class T,int D>SPH_HD T close_pair_taper(const T (&dx)[D],T hi,T hj,T crit,T fold){
 T ei(0),ej(0);for(int d=0;d<D;++d){ei+=(dx[d]/hi)*(dx[d]/hi);ej+=(dx[d]/hj)*(dx[d]/hj);}
 const T eta=crk_force::minimum(sqrt(ei),sqrt(ej));if(eta<crit){const T z=(eta-crit)/fold;return exp(-z*z);}return T(1);
}
template<class T,int D>SPH_HD T pair_phi(const T* ji,const T* jj,const T (&dx)[D],T hi,T hj,T crit,T fold,int limiter){
 T gi(0),gj(0);for(int d=0;d<D;++d){T ci(0),cj(0);for(int c=0;c<D;++c){ci+=ji[d*D+c]*(T(.5)*dx[c]);cj+=jj[d*D+c]*(T(.5)*dx[c]);}gi+=ci*(T(.5)*dx[d]);gj+=cj*(T(.5)*dx[d]);}
 const T ri=abs(gj)>T(1e-30)?gi/gj:T(1),rj=abs(gi)>T(1e-30)?gj/gi:T(1);
 T phi=crk_force::limiter(crk_force::minimum(ri,rj),limiter)*close_pair_taper(dx,hi,hj,crit,fold);
 return crk_force::maximum(crk_force::minimum(phi,T(1)),T(0));
}
}
