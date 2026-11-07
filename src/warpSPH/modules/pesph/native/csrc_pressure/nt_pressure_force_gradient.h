#pragma once
#include "nt_pressure_force_shape.h"
#include "kernels/gradient_shape.h"
namespace sph_native::frontend::pesph_force {
template<class T,int D>SPH_HD void raw_gradient(const T (&x)[D],T r,T h,int kernel,T (&g)[D],T (&H)[D*D],T (&gh)[D],bool partials){
 for(int d=0;d<D;++d){g[d]=gh[d]=T(0);for(int e=0;e<D;++e)H[d*D+e]=T(0);}
 const T q=r/h;if(q>T(1))return;
 const T C=normalization<T,D>(kernel),raw_first=pesph_sums::shape_1<T,D>(q,kernel),first=warp_compat::gradient_shape_derivative<T,D>(q,kernel,raw_first),scale=C/integer_power(h,D+1),epsilon=sizeof(T)==4?T(1e-7):T(1e-15),den=r>epsilon?r:epsilon;
 for(int d=0;d<D;++d)g[d]=(x[d]/den)*(first*scale);
 if(!partials)return;
 const T second=shape_second<T,D>(q,kernel),k1=first*C/integer_power(h,D+1),k2=second*C/integer_power(h,D+2);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
 T support_shape;if constexpr(sizeof(T)==4)support_shape=__fadd_rn(__fmul_rn(q,second),__fmul_rn(T(D+1),first));else support_shape=__dadd_rn(__dmul_rn(q,second),__dmul_rn(T(D+1),first));
#else
 const T support_left=warp_compat::rounded_scalar_term(q*second),support_right=warp_compat::rounded_scalar_term(T(D+1)*first),support_shape=support_left+support_right;
#endif
 const T support=(-C/integer_power(h,D+2))*support_shape;
 for(int d=0;d<D;++d){gh[d]=x[d]/den*support;for(int e=0;e<D;++e){T A=x[d]*x[e]/(r*r+epsilon*epsilon*h*h);if(q<epsilon&&d==e)A=T(1);const T B=-x[d]*x[e]/(r*r*r+epsilon*epsilon*epsilon*h*h*h)+(d==e?T(1)/(r+epsilon*epsilon*h):T(0));H[d*D+e]=warp_compat::reference_weighted_sum(A,k2,B,k1);}}
}
template<class T,int D>SPH_HD void gradient_value(const T (&x)[D],T r,T h,int kernel,int support,T normalization,T (&g)[D]){
 T a[D],b[D],H[D*D],gh[D],negative[D];for(int d=0;d<D;++d)negative[d]=-x[d];
 if(support==14||support==15){raw_gradient<T,D>(x,r,h,kernel,a,H,gh,false);if(support==15)raw_gradient<T,D>(negative,r,h,kernel,b,H,gh,false);else raw_gradient<T,D>(x,r,h,kernel,b,H,gh,false);for(int d=0;d<D;++d)g[d]=normalization*((support==15?a[d]-b[d]:a[d]+b[d])/T(2));}
 else{raw_gradient<T,D>(x,r,support==13?(h+h)/T(2):h,kernel,a,H,gh,false);for(int d=0;d<D;++d)g[d]=normalization*a[d];}
}
template<class T,int D>SPH_HD void gradient_tangent(const T (&x)[D],T r,T h,const T (&dx)[D],T dh,int kernel,int support,T normalization,T (&out)[D]){
 auto product=[&](const T (&v)[D],T width,const T (&dv)[D],T dw,T (&z)[D]){T g[D],H[D*D],gh[D];raw_gradient<T,D>(v,r,width,kernel,g,H,gh,true);for(int d=0;d<D;++d){z[d]=T(0);for(int e=0;e<D;++e)z[d]+=H[d*D+e]*dv[e];z[d]+=gh[d]*dw;}};
 T a[D],b[D],negative[D],negative_d[D];for(int d=0;d<D;++d){negative[d]=-x[d];negative_d[d]=-dx[d];}
 if(support==14||support==15){product(x,h,dx,dh,a);if(support==15)product(negative,h,negative_d,dh,b);else product(x,h,dx,dh,b);for(int d=0;d<D;++d)out[d]=normalization*((support==15?a[d]-b[d]:a[d]+b[d])/T(2));}
 else{product(x,support==13?(h+h)/T(2):h,dx,support==13?(dh+dh)/T(2):dh,a);for(int d=0;d<D;++d)out[d]=normalization*a[d];}
}
template<class T,int D,class Scatter>SPH_HD T gradient_reverse(const T (&x)[D],T r,T h,const T (&bar)[D],int kernel,int support,T normalization,const Scatter& scatter){
 T total_h(0),normalized[D];for(int d=0;d<D;++d)normalized[d]=normalization*bar[d];
 auto pull=[&](const T (&v)[D],T width,const T (&b)[D],T sign){T g[D],H[D*D],gh[D],bx[D];raw_gradient<T,D>(v,r,width,kernel,g,H,gh,true);T bh(0);for(int d=0;d<D;++d){bx[d]=T(0);for(int e=0;e<D;++e)bx[d]+=H[d*D+e]*b[e];bh+=gh[d]*b[d];}for(int d=0;d<D;++d)scatter(d,sign*bx[d]);return bh;};
 if(support==14||support==15){T half[D],other[D],negative[D];for(int d=0;d<D;++d){half[d]=normalized[d]/T(2);other[d]=support==15?-half[d]:half[d];negative[d]=-x[d];}if(support==15)total_h+=pull(negative,h,other,T(-1));else total_h+=pull(x,h,other,T(1));total_h+=pull(x,h,half,T(1));}
 else{const T bh=pull(x,support==13?(h+h)/T(2):h,normalized,T(1));if(support==13){total_h+=bh/T(2);total_h+=bh/T(2);}else total_h+=bh;}return total_h;
}
}
