#pragma once
#include "nt_workReduction.h"
#include "execution/atomic.h"
namespace sph_native::frontend::work_reduction {
struct ProductBuffers{Tensors directions,gradients;Tensor bar,output;int64_t mask;bool jvp,deterministic;};
template<class T,int D,class Sources>struct ProductRow {
    const T *velocity,*work,*entropy,*bar,*dv,*dw,*ds;T *gv,*gw,*gs,*out;
    Sources sources;int64_t start,rows;bool jvp,deterministic;
    SPH_HD void add(T* p,int64_t at,T v)const{if(!p)return;if(deterministic)p[at]+=v;else add_atomic(p+at,v);}
    SPH_HD void row(int64_t local)const {
        const int64_t i=local+start;T sum=0;
        sources.each(local,0,1,[&](neighborhood::Neighbor edge){
            const int64_t j=edge.reference;T delta[D],dot=0,ddot=0;
            for(int d=0;d<D;++d){delta[d]=velocity[j*D+d]-velocity[i*D+d];dot+=delta[d]*work[edge.edge*D+d];
                if(jvp)ddot+=delta[d]*(dw?dw[edge.edge*D+d]:T(0))+work[edge.edge*D+d]*(dv?dv[j*D+d]-dv[i*D+d]:T(0));}
            T fraction=1,di=0,dj=0;
            if(entropy) {
                const T si=entropy[i],sj=entropy[j],ai=std::abs(si),aj=std::abs(sj),raw=ai+aj;
                const T tiny=std::numeric_limits<T>::min(),den=raw>tiny?raw:tiny;
                fraction=T(.5);
                if(std::abs(dot)>T(1e-15)&&std::abs(si-sj)>T(1e-15)) {
                    const T num=dot>T(0)?aj:ai;fraction=num/den;
                    const T sign_i=si>T(0)?T(1):si<T(0)?T(-1):T(0);
                    const T sign_j=sj>T(0)?T(1):sj<T(0)?T(-1):T(0);
                    di=((dot>T(0)?T(0):sign_i)-(raw>=tiny?fraction*sign_i:T(0)))/den;
                    dj=((dot>T(0)?sign_j:T(0))-(raw>=tiny?fraction*sign_j:T(0)))/den;
                }
            }
            if(jvp){sum+=fraction*ddot;if(entropy)sum+=dot*(di*(ds?ds[i]:T(0))+dj*(ds?ds[j]:T(0)));}
            else {
                const T b=bar?bar[local]:T(0),bd=b*fraction;
                for(int d=0;d<D;++d){add(gv,j*D+d,bd*work[edge.edge*D+d]);add(gv,i*D+d,-bd*work[edge.edge*D+d]);add(gw,edge.edge*D+d,bd*delta[d]);}
                add(gs,i,b*dot*di);add(gs,j,b*dot*dj);
            }
        });
        if(jvp)out[local]=sum;
    }
    SPH_HD void operator()(int64_t i)const{if(deterministic&&!jvp)for(int64_t j=0;j<rows;++j)row(j);else row(i);}
};
template<class T,int D,class Launch,class Source>void product_source(const Tensors& t,const ProductBuffers& b,int64_t start,const Launch& launch,Source source) {
    ProductRow<T,D,Source> row{ptr<T>(t[0]),ptr<T>(t[1]),ptr<T>(t[5]),ptr<T>(b.bar),ptr<T>(b.directions[0]),ptr<T>(b.directions[1]),ptr<T>(b.directions[5]),
        b.gradients[0].defined()?b.gradients[0].mutable_data_ptr<T>():nullptr,b.gradients[1].defined()?b.gradients[1].mutable_data_ptr<T>():nullptr,
        b.gradients[5].defined()?b.gradients[5].mutable_data_ptr<T>():nullptr,b.jvp?b.output.mutable_data_ptr<T>():nullptr,
        source,start,t[2].size(0),b.jvp,b.deterministic};
    launch(b.deterministic&&!b.jvp?1:row.rows,row);
}
template<class T,int D,class Launch>void product_typed(const Tensors& t,const ProductBuffers& b,int64_t start,const Launch& launch) {
    const auto offsets=index_view(t[3]);const auto* counts=ptr<int32_t>(t[2]);
    if(t[4].scalar_type()==ScalarType::Long)product_source<T,D>(t,b,start,launch,neighborhood::Csr<int64_t,IndexView>{offsets,counts,ptr<int64_t>(t[4])});
    else product_source<T,D>(t,b,start,launch,neighborhood::Csr<int32_t,IndexView>{offsets,counts,ptr<int32_t>(t[4])});
}
template<class T,class Launch>void product_dimension(const Tensors& t,const ProductBuffers& b,int64_t start,const Launch& launch) {
    switch(t[0].size(1)){case 1:product_typed<T,1>(t,b,start,launch);break;case 2:product_typed<T,2>(t,b,start,launch);break;case 3:product_typed<T,3>(t,b,start,launch);break;}
}
template<class Launch>void product_dispatch(const Tensors& t,const ProductBuffers& b,int64_t start,const Launch& launch) {
    if(t[0].scalar_type()==ScalarType::Float)product_dimension<float>(t,b,start,launch);else product_dimension<double>(t,b,start,launch);
}
}
