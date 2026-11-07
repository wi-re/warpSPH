#pragma once
#include "kernels/warp_derivatives.h"
namespace sph_native::frontend {
// Preserve the reference gradient value as well as its custom derivative.
// A near-origin spline's subtracted powers can round differently from the
// smooth native radial expansion; star-work normal derivatives observe it.
template<class T,int D>SPH_HD void reference_gradient(const T (&dx)[D],T radius,T h,int kernel,T norm,T (&out)[D]){
 for(int d=0;d<D;++d)out[d]=T(0);if(h<=T(0)||radius>h)return;
 const auto f=radial_shape<T,D>(radius/h,kernel);const T first=warp_compat::gradient_shape_derivative<T,D>(radius/h,kernel,f.d1);
 const T weight=first*(normalization<T,D>(kernel)/power<T,D>(h,D+1));const T eps=sizeof(T)==4?T(1e-7):T(1e-15),den=radius>eps?radius:eps;
 for(int d=0;d<D;++d)out[d]=norm*(dx[d]/den*weight);
}
}
