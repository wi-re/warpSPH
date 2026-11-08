#pragma once
#include "execution/dispatch.h"
#include "math/queryGeometry.h"
#include "polyfit/native/csrc_polyfit/nt_polyfit_kernel.h"
namespace sph_native::frontend::sum {
// Warp float max treats a lone NaN as missing. CPU keeps the first signed
// zero on an equality; GPU follows its fmax intrinsic. Adjoint ties choose j.
template<class T>SPH_HD T maximum_support(T a,T b){
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
 return ::fmax(a,b);
#else
 return a>=b?a:(b==b?b:a);
#endif
}

template<class T,int D>struct KernelZeroPair{T x[D]{},bx[D]{},bhi{},bhj{},bA{},bB[D]{};};
// Shared literal replay of the unused corrected kernel value behind a gate.
template<class T,int D>SPH_HD KernelZeroPair<T,D> kernel_zero(const RowArgs<T,D>& a,const T* A,const T* B,T scale,int64_t i,int64_t j){
   KernelZeroPair<T,D> result{};auto& x=result.x;auto& bx=result.bx;auto& bB=result.bB;T& bhi=result.bhi;T& bhj=result.bhj;T& bA=result.bA;const T r=QueryGeometry<T,D>(a.qx+i*D,a.lo,a.hi,a.periodic).distance(a.rx+j*D,x);
   auto value=[&](T h){return polyfit::LiteralKernel<T,D>{x,r,h,a.kernel}.value();};
   const T hi=a.qh[i],hj=a.rh[j];T w;
   if(a.support==14||a.support==15)w=(value(hi)+value(hj))/T(2);
   else w=value(a.support==11?hi:a.support==12?hj:a.support==13?(hi+hj)/T(2):maximum_support(hi,hj));
   T bw=0;if(A){T p=0;for(int c=0;c<D;++c)p+=B[i*D+c]*x[c];p+=T(1);
    const T bproduct=(w*scale)*T(0),bp=A[i]*bproduct;bA=p*bproduct;bw=(A[i]*p)*T(0);
    for(int c=0;c<D;++c){bB[c]=x[c]*bp;bx[c]+=B[i*D+c]*bp;}}
   bw*=scale;
   auto one=[&](T h,T seed,T& bh){if(h==T(0)){bh+=T(NAN);for(int c=0;c<D;++c)bx[c]+=T(NAN);}
    else polyfit::LiteralKernel<T,D>{x,r,h,a.kernel}.value_reverse(seed,bx,bh);};
   if(a.support==14||a.support==15){one(hj,bw/T(2),bhj);one(hi,bw/T(2),bhi);}
   else if(a.support==11)one(hi,bw,bhi);else if(a.support==12)one(hj,bw,bhj);
   else if(a.support==13){T bh=0;one((hi+hj)/T(2),bw,bh);bhi=bhj=bh/T(2);}
   else if(!std::isnan(hi)&&(std::isnan(hj)||hi>hj))one(maximum_support(hi,hj),bw,bhi);else one(maximum_support(hi,hj),bw,bhj);
   return result;
}
}
