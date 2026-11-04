#pragma once
#include "kernels/regularization.h"
#include "execution/dispatch.h"
#include "kernels/evaluation.h"
#include "math/distance.h"
namespace sph_native::frontend::shift_pairs {
// The frontend implicit solver consumes the reference's epsilon-regularized
// Hessian, which differs from the exact analytic native kernel primitive near
// the origin. Reuse its radial jet and retain this regularization policy.
template<class T,int D>SPH_HD void regularized_hessian(const T (&dx)[D],T h,int kernel,const RadialJet<T>& f,T* out) {
    T r2=T(0);for(int c=0;c<D;++c)r2+=dx[c]*dx[c];const T radius=scalar_sqrt(r2),q=radius/h;
    if(q>T(1)){for(int c=0;c<D*D;++c)out[c]=T(0);return;}
    const T C=normalization<T,D>(kernel),k1=f.d1*C/power<T,D>(h,D+1),k2=f.d2*C/power<T,D>(h,D+2);
    const T eps=sizeof(T)==4?T(1e-7):T(1e-15),e2=eps*eps,e3=e2*eps;
    const T s=radius*radius+e2*h*h,cube=radius*radius*radius+e3*h*h*h;
    for(int a=0;a<D;++a)for(int b=0;b<D;++b) {
        const T xx=dx[a]*dx[b];T A=xx/s;if(q<eps&&a==b)A=T(1);
        T B=-xx/cube;if(a==b)B+=T(1)/(radius+e2*h);
        out[a*D+b]=A*k2+B*k1;
    }
}
template<class T,int D>struct Row {
    const T *x,*h,*lo,*hi;const bool* periodic;IndexView rows,columns;T *value,*gradient,*hessian;int kernel;
    SPH_HD void operator()(int64_t e)const {
        const int64_t i=rows[e],j=columns[e];T dx[D];warp_compat::minimum_image_displacement<T,D>(x+i*D,x+j*D,lo,hi,periodic,dx);
        const auto k=evaluate_kernel<T,D>(dx,h[i],kernel);value[e]=k.value;
        T r2=T(0);for(int c=0;c<D;++c)r2+=dx[c]*dx[c];
        const T scale=warp_compat::gradient_scale(scalar_sqrt(r2));
        for(int c=0;c<D;++c)gradient[e*D+c]=k.gradient[c]*scale;
        regularized_hessian(dx,h[i],kernel,k.shape,hessian+e*D*D);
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
