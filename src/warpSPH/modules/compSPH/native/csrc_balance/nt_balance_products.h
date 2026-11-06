#pragma once
#include "nt_balance.h"
#include "math/pair_ad.h"
#include "execution/atomic.h"
#include <type_traits>
namespace sph_native::frontend::balance {
constexpr int ProductSlots=OUTPUT+FIELDS;
struct ProductBuffers{Buffers primal;Tensor bar;Tensors directions,gradients;int64_t mask;bool jvp,deterministic;};
template<class T,int D,bool Reverse>struct ProductFields {
    using S=pair_ad::Number<T,Reverse,256>;
    Operator<T,D> primal;pair_ad::Trace<T,256>* trace;
    const T* direction[ProductSlots];int64_t mask;
    SPH_HD S read(int slot,int64_t at,const T* pointer)const {
        const bool active=Reverse?bool(mask&(int64_t(1)<<slot)):direction[slot]!=nullptr;
        return S::leaf(pointer[at],direction[slot]?direction[slot][at]:T(0),trace,slot,at,active);
    }
    SPH_HD S field(int k,int64_t at)const{return read(OUTPUT+k,at,primal.f[k]);}
    SPH_HD S mass(int64_t at)const{return read(MASS,at,primal.a.mass);}
    SPH_HD bool has(int k)const{return primal.f[k]!=nullptr;}
};
template<class T,int D,class Source,bool Reverse>struct ProductRow {
    ProductFields<T,D,Reverse> fields;Source sources;const T* bar;T *out,*grad[ProductSlots];int64_t rows;bool deterministic;
    SPH_HD void row(int64_t i)const {
        if(!fields.primal.allowed(i))return;
        sources.each(i,0,1,[&](neighborhood::Neighbor edge){
            if(!reference_allowed(fields.primal.a.rkind[edge.reference],fields.primal.a.direction))return;
            using Trace=pair_ad::Trace<T,256>;using Storage=std::conditional_t<Reverse,Trace,char>;
            Storage storage;auto env=fields;if constexpr(Reverse)env.trace=&storage;
            const auto value=fraction<typename ProductFields<T,D,Reverse>::S,D>(env,i,edge.reference,edge,fields.primal.scheme);
            if constexpr(Reverse) {
                value.seed(bar?bar[edge.edge]:T(0));env.trace->reverse();
                for(int k=0;k<env.trace->inputs;++k) {
                    const auto leaf=env.trace->leaves[k];const T v=env.trace->nodes[leaf.node].bar;
                    if(deterministic)grad[leaf.slot][leaf.at]+=v;else add_atomic(grad[leaf.slot]+leaf.at,v);
                }
            } else out[edge.edge]=value.d;
        });
    }
    SPH_HD void operator()(int64_t i)const{if(deterministic&&Reverse)for(int64_t j=0;j<rows;++j)row(j);else row(i);}
};
struct ProductRows {
    const ProductBuffers& b;
    template<class T,int D,class Launch,class Source,bool Reverse>
    void launch_source(int64_t n,RowArgs<T,D> a,const Launch& launch,Source source)const {
        ProductRow<T,D,Source,Reverse> row{};row.fields.primal.a=a;row.fields.primal.scheme=b.primal.scheme;
        for(int k=0;k<FIELDS;++k)row.fields.primal.f[k]=ptr<T>(b.primal.fields[k]);
        for(int k=0;k<ProductSlots;++k){row.fields.direction[k]=ptr<T>(b.directions[k]);row.grad[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
        row.sources=source;row.fields.mask=b.mask;row.bar=ptr<T>(b.bar);row.out=b.jvp?b.primal.output.mutable_data_ptr<T>():nullptr;
        row.rows=n;row.deterministic=b.deterministic;launch(b.deterministic&&Reverse?1:n,row);
    }
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        if(a.neighbors.wide) {
            auto source=neighborhood::csr_view<int64_t>(a);
            if(b.jvp)launch_source<T,D,Launch,decltype(source),false>(n,a,launch,source);else launch_source<T,D,Launch,decltype(source),true>(n,a,launch,source);
        } else {
            auto source=neighborhood::csr_view<int32_t>(a);
            if(b.jvp)launch_source<T,D,Launch,decltype(source),false>(n,a,launch,source);else launch_source<T,D,Launch,decltype(source),true>(n,a,launch,source);
        }
    }
};
}
