#pragma once
#include "torch/validation.h"
#include "math/symmetric.h"
#include "execution/dispatch.h"
#include <limits>
namespace sph_native::frontend::crk_terms {
template<class T,int D> struct Row {
    const T *m0,*m1,*m2,*dm0,*dm1,*dm2;
    const int32_t* counts;
    T *A,*B,*gradA,*gradB;
    SPH_HD void operator()(int64_t i)const {
        const T* matrix=m2+i*D*D;
        T inv[D*D],mv[D]={};
        symmetric_inverse<T,D>(matrix,T(D)*std::numeric_limits<T>::epsilon(),inv);
        for(int a=0;a<D;++a)for(int b=0;b<D;++b)mv[a]+=inv[a*D+b]*m1[i*D+b];
        T denominator=m0[i];for(int a=0;a<D;++a)denominator-=m1[i*D+a]*mv[a];
        T determinant=matrix[0];
        if constexpr(D==2)determinant=matrix[0]*matrix[3]-matrix[1]*matrix[2];
        if constexpr(D==3)determinant=matrix[0]*(matrix[4]*matrix[8]-matrix[5]*matrix[7])-
            matrix[1]*(matrix[3]*matrix[8]-matrix[5]*matrix[6])+matrix[2]*(matrix[3]*matrix[7]-matrix[4]*matrix[6]);
        const bool singular=std::abs(determinant)<T(1e-14)||counts[i]<2;
        const T value=T(1)/denominator;
        A[i]=singular?T(1):value;
        for(int a=0;a<D;++a)B[i*D+a]=singular?T(0):-mv[a];
        for(int k=0;k<D;++k) {
            T t2=T(0),t4=T(0);
            for(int a=0;a<D;++a) {
                t2+=dm1[i*D*D+k*D+a]*mv[a];
                for(int b=0;b<D;++b)t4+=mv[a]*dm2[i*D*D*D+(k*D+a)*D+b]*mv[b];
            }
            gradA[i*D+k]=singular?T(0):-value*value*(dm0[i*D+k]-T(2)*t2+t4);
            for(int a=0;a<D;++a) {
                T g=T(0);
                for(int b=0;b<D;++b) {
                    g-=inv[a*D+b]*dm1[i*D*D+k*D+b];
                    for(int c=0;c<D;++c)g+=inv[a*D+b]*dm2[i*D*D*D+(k*D+b)*D+c]*mv[c];
                }
                gradB[i*D*D+k*D+a]=singular?T(0):g;
            }
        }
    }
};
template<class T,int D,class Launch>void launch_typed(const Tensors& t,const Tensors& o,const Launch& launch) {
    launch(t[0].size(0),Row<T,D>{ptr<T>(t[0]),ptr<T>(t[1]),ptr<T>(t[2]),ptr<T>(t[3]),ptr<T>(t[4]),ptr<T>(t[5]),
        ptr<int32_t>(t[6]),o[0].mutable_data_ptr<T>(),o[1].mutable_data_ptr<T>(),o[2].mutable_data_ptr<T>(),o[3].mutable_data_ptr<T>()});
}
template<class T,class Launch>void dimension(const Tensors& t,const Tensors& o,const Launch& launch) {
    switch(t[1].size(1)){case 1:launch_typed<T,1>(t,o,launch);break;
        case 2:launch_typed<T,2>(t,o,launch);break;case 3:launch_typed<T,3>(t,o,launch);break;}
}
template<class Launch>void dispatch(const Tensors& t,const Tensors& o,const Launch& launch) {
    if(t[0].scalar_type()==ScalarType::Float)dimension<float>(t,o,launch);else dimension<double>(t,o,launch);
}
}
