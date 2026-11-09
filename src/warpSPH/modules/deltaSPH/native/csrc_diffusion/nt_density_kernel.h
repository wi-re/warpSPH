#pragma once
#include "native/csrc/warp_gradient.h"
namespace sph_native::frontend::delta {
// The raw jet product rule subtracts O(1) terms in Wendland's first
// derivative. Delta's 1/r flux amplifies that FP32 cancellation. Evaluate
// Warp's explicit gradient polynomials, including its custom Hessian.
template<class T,int D>SPH_HD T density_first(T q){return T(D==1?-12:-20)*q*warp_compat::clamped_power(T(1)-q,D==1?2:3);}
template<class T,int D>SPH_HD T density_second(T q){return D==1?T(-12)*(T(3)*(q*q)-T(4)*q+T(1)):T(20)*(T(4)*q-T(1))*warp_compat::clamped_power(T(1)-q,2);}
template<class T,int D>SPH_HD void density_gradient_value(const T (&dx)[D],T r,T h,int kernel,T (&g)[D]){
 if(kernel!=0){reference_gradient<T,D>(dx,r,h,kernel,T(1),g);return;}
 for(int d=0;d<D;++d)g[d]=T(0);if(h<=T(0)||r>h)return;
 const T weight=density_first<T,D>(r/h)*(normalization<T,D>(kernel)/power<T,D>(h,D+1)),eps=sizeof(T)==4?T(1e-7):T(1e-15),den=r>eps?r:eps;
 for(int d=0;d<D;++d)g[d]=dx[d]/den*weight;
}
template<class T,int D,class Regularization=T>SPH_HD void density_gradient_partials(const T (&dx)[D],T r,T h,int kernel,T (&gx)[D*D],T (&gh)[D]){
 T w=0,g[D]={},wx[D]={},wh=0;warp_compat::kernel_derivatives<T,D>(dx,r,h,kernel,w,g,wx,wh,gx,gh);
 if(kernel!=0||h<=T(0)||r>h)return;
 const T q=r/h,first=density_first<T,D>(q),second=density_second<T,D>(q),C=normalization<T,D>(kernel),hd=power<T,D>(h,D),k1=C*first/(hd*h),k2=C*second/(hd*h*h),eps=sizeof(Regularization)==4?T(1e-7):T(1e-15),den=r>eps?r:eps;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
 T support_shape;if constexpr(sizeof(T)==4)support_shape=__fadd_rn(__fmul_rn(q,second),__fmul_rn(T(D+1),first));else support_shape=__dadd_rn(__dmul_rn(q,second),__dmul_rn(T(D+1),first));
#else
 volatile T left=q*second,right=T(D+1)*first;const T support_shape=left+right;
#endif
 for(int a=0;a<D;++a){gh[a]=-dx[a]/den*C*support_shape/(hd*h*h);
  for(int b=0;b<D;++b){T A=dx[a]*dx[b]/(r*r+eps*eps*h*h);if(q<eps&&a==b)A=T(1);const T B=-dx[a]*dx[b]/(r*r*r+eps*eps*eps*h*h*h)+(a==b?T(1)/(r+eps*eps*h):T(0));gx[a*D+b]=warp_compat::reference_weighted_sum(A,k2,B,k1);}
 }
}
}
