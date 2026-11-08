#pragma once
#include "kernels/regularization.h"
#include "execution/dispatch.h"
#include "kernels/evaluation.h"
#include "math/distance.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_force_gradient.h"
namespace sph_native::frontend::shift_pairs {
// These manual derivative values retain Warp's raw spline polynomials and
// epsilon-regularized Hessian, including cancellation at the exact origin.
template<class T,int D>struct Row {
    const T *x,*h,*lo,*hi;const bool* periodic;IndexView rows,columns;T *value,*gradient,*hessian;int kernel;
    SPH_HD void operator()(int64_t e)const {
        const int64_t i=rows[e],j=columns[e];T dx[D];warp_compat::minimum_image_displacement<T,D>(x+i*D,x+j*D,lo,hi,periodic,dx);
        T r2=T(0);for(int c=0;c<D;++c)r2+=warp_compat::rounded_scalar_term(dx[c]*dx[c]);const T radius=scalar_sqrt(r2),q=radius/h[i];
        value[e]=q>T(1)?T(0):pesph_sums::shape_0<T,D>(q,kernel)*normalization<T,D>(kernel)/pesph_sums::integer_power(h[i],D);
        T g[D],H[D*D],gh[D];pesph_force::raw_gradient<T,D>(dx,radius,h[i],kernel,g,H,gh,true);
        for(int c=0;c<D;++c)gradient[e*D+c]=g[c];for(int c=0;c<D*D;++c)hessian[e*D*D+c]=H[c];
    }
};
template<class T,int D,class Launch>void typed(const Tensors& f,const Tensors& out,int kernel,const Launch& launch) {
    launch(f[5].numel(),Row<T,D>{ptr<T>(f[0]),ptr<T>(f[1]),ptr<T>(f[2]),ptr<T>(f[3]),ptr<bool>(f[4]),index_view(f[5]),index_view(f[6]),out[0].mutable_data_ptr<T>(),out[1].mutable_data_ptr<T>(),out[2].mutable_data_ptr<T>(),kernel});
}
template<class T,class Launch>void dimension(const Tensors& f,const Tensors& out,int D,int kernel,const Launch& launch) {
    switch(D){case 1:typed<T,1>(f,out,kernel,launch);break;case 2:typed<T,2>(f,out,kernel,launch);break;case 3:typed<T,3>(f,out,kernel,launch);break;}
}
template<class Launch>void dispatch(const Tensors& f,const Tensors& out,int D,int kernel,const Launch& launch) {
    if(f[0].scalar_type()==ScalarType::Float)dimension<float>(f,out,D,kernel,launch);
    else dimension<double>(f,out,D,kernel,launch);
}
}
