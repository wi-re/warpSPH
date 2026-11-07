#pragma once
#include "config.h"
#include <cmath>
namespace sph_native::frontend::reconstruction {
using std::abs;
template<class T>SPH_HD T limited_increment(int limiter,T difference,T delta){
 if(limiter==0||limiter==3)return delta;if(difference*delta<=T(0))return T(0);
 if(limiter==1)return T(2)*difference*delta/(difference+delta);
 if(limiter==2){T a=T(2)*abs(difference),b=T(.5)*abs(difference+delta),c=T(2)*abs(delta);T mag=a<b?a:b;mag=mag<c?mag:c;return delta>T(0)?mag:-mag;}return T(0);
}
template<class T>SPH_HD void states(int limiter,T qi,T qj,T di,T dj,T interface,T& right,T& left){
 di=limited_increment(limiter,qi-qj,di);dj=limited_increment(limiter,qi-qj,dj);if(limiter==3&&di*dj<T(0))di=dj=T(0);
 right=qi-(T(.5)-interface)*di;left=qj+(T(.5)+interface)*dj;
}
}
