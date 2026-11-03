#pragma once
#include "execution/neighborhood.h"
#include "execution/dispatch.h"
#include <limits>
namespace sph_native::frontend::work_reduction {
template<class T,int D>struct Operator {
    const T *velocity,*work,*entropy;
    T* output;
    int64_t start;
    SPH_HD int64_t prepare(int64_t i)const{return i;}
    SPH_HD bool allowed(int64_t)const{return true;}
    SPH_HD neighborhood::Sums<T,1> identity(int64_t)const{return {};}
    SPH_HD void interact(int64_t i,int64_t j,neighborhood::Neighbor edge,neighborhood::Sums<T,1>& out)const {
        T dot=T(0);
        for(int d=0;d<D;++d)dot+=(velocity[j*D+d]-velocity[(i+start)*D+d])*work[edge.edge*D+d];
        T fraction=T(1);
        if(entropy) {
            const T si=entropy[i+start],sj=entropy[j];fraction=T(.5);
            if(std::abs(dot)>T(1e-15)&&std::abs(si-sj)>T(1e-15)) {
                const T denominator=std::abs(si)+std::abs(sj);
                fraction=(dot>T(0)?std::abs(sj):std::abs(si))/
                    (denominator>std::numeric_limits<T>::min()?denominator:std::numeric_limits<T>::min());
            }
        }
        out.values[0]+=fraction*dot;
    }
    SPH_HD void finish(int64_t i,const neighborhood::Sums<T,1>& out)const{output[i]=out.values[0];}
};
struct Loader {
    SPH_HD bool allowed(int64_t)const{return true;}
    SPH_HD int64_t load(int64_t j)const{return j;}
};
template<class T,int D,class Executor,class Launch>
void typed(const Tensors& t,const Tensor& out,int64_t start,const Launch& launch) {
    Operator<T,D> op{ptr<T>(t[0]),ptr<T>(t[1]),ptr<T>(t[5]),out.mutable_data_ptr<T>(),start};
    const auto offsets=index_view(t[3]);const auto* counts=ptr<int32_t>(t[2]);
    if(t[4].scalar_type()==ScalarType::Long)
        Executor{}(t[2].size(0),op,neighborhood::Csr<int64_t,IndexView>{offsets,counts,ptr<int64_t>(t[4])},launch);
    else Executor{}(t[2].size(0),op,neighborhood::Csr<int32_t,IndexView>{offsets,counts,ptr<int32_t>(t[4])},launch);
}
template<class T,class Executor,class Launch>
void dimension(const Tensors& t,const Tensor& out,int64_t start,const Launch& launch) {
    switch(t[0].size(1)){case 1:typed<T,1,Executor>(t,out,start,launch);break;
        case 2:typed<T,2,Executor>(t,out,start,launch);break;case 3:typed<T,3,Executor>(t,out,start,launch);break;}
}
template<class Executor,class Launch>void dispatch(const Tensors& t,const Tensor& out,int64_t start,const Launch& launch) {
    if(t[0].scalar_type()==ScalarType::Float)dimension<float,Executor>(t,out,start,launch);
    else dimension<double,Executor>(t,out,start,launch);
}
struct Serial {
    template<class Op,class Traversal,class Launch>
    void operator()(int64_t n,Op op,Traversal csr,const Launch& launch)const {
        launch(n,neighborhood::Row<Op,Traversal,Loader>{op,csr,{}});
    }
};
}
