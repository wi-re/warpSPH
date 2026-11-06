#pragma once
#include "torch/validation.h"
#include "math/small_pinv.h"
#include "math/pair_ad.h"
#include "execution/dispatch.h"
#include <limits>
#include <type_traits>
namespace sph_native::frontend::crk_terms {
template<class T,int D>SPH_HD T determinant(const T* m) {
    if constexpr(D==1)return m[0];
    if constexpr(D==2)return m[0]*m[3]-m[1]*m[2];
    if constexpr(D==3)return m[0]*(m[4]*m[8]-m[5]*m[7])-m[1]*(m[3]*m[8]-m[5]*m[6])+m[2]*(m[3]*m[7]-m[4]*m[6]);
}
template<class S,int D>SPH_HD void algebra(S m0,const S* m1,const S* inv,const S* dm0,const S* dm1,const S* dm2,S* out) {
    S mv[D]={},left[D]={};
    for(int a=0;a<D;++a)for(int b=0;b<D;++b){mv[a]+=inv[a*D+b]*m1[b];left[a]+=m1[b]*inv[b*D+a];}
    S denominator=m0;for(int a=0;a<D;++a)denominator-=m1[a]*mv[a];
    const S value=S(1)/denominator;out[0]=value;
    for(int a=0;a<D;++a)out[1+a]=-mv[a];
    for(int k=0;k<D;++k) {
        S t2(0),t4(0);
        for(int a=0;a<D;++a) {
            t2+=dm1[k*D+a]*mv[a];
            for(int b=0;b<D;++b)t4+=left[a]*dm2[(k*D+a)*D+b]*mv[b];
        }
        out[1+D+k]=-value*value*(dm0[k]-S(2)*t2+t4);
        for(int a=0;a<D;++a) {
            S g(0);
            for(int b=0;b<D;++b) {
                g-=inv[a*D+b]*dm1[k*D+b];
                for(int c=0;c<D;++c)g+=inv[a*D+b]*dm2[(k*D+b)*D+c]*mv[c];
            }
            out[1+2*D+k*D+a]=g;
        }
    }
}
template<class T,int D>SPH_HD bool prepare(int64_t i,const T* const* fields,const int32_t* counts,T* inverse) {
    const T* matrix=fields[2]+i*D*D;
    if(counts[i]<2||std::abs(determinant<T,D>(matrix))<T(1e-14))return false;
    small_pinv<T,D>(matrix,T(D)*std::numeric_limits<T>::epsilon(),inverse);
    T projection=0;
    for(int a=0;a<D;++a)for(int b=0;b<D;++b)projection+=fields[1][i*D+a]*inverse[a*D+b]*fields[1][i*D+b];
    const T schur=fields[0][i]-projection;
    return std::isfinite(schur)&&schur>T(32)*std::numeric_limits<T>::epsilon()*(std::abs(fields[0][i])+std::abs(projection));
}
template<int D>SPH_HD int width(int k){return k==0?1:k==1||k==3?D:k==2||k==4?D*D:D*D*D;}
template<class T,int D>struct Row {
    const T* fields[6];const int32_t* counts;T* outputs[4];
    SPH_HD void operator()(int64_t i)const {
        T inv[D*D],out[1+2*D+D*D]={};
        const bool active=prepare<T,D>(i,fields,counts,inv);
        if(active)algebra<T,D>(fields[0][i],fields[1]+i*D,inv,fields[3]+i*D,fields[4]+i*D*D,fields[5]+i*D*D*D,out);
        else out[0]=T(1);
        outputs[0][i]=out[0];
        for(int a=0;a<D;++a){outputs[1][i*D+a]=out[1+a];outputs[2][i*D+a]=out[1+D+a];}
        for(int a=0;a<D*D;++a)outputs[3][i*D*D+a]=out[1+2*D+a];
    }
};
template<class T,int D,bool Reverse>struct ProductRow {
    const T* fields[6];const int32_t* counts;const T* seeds[6];T* outputs[6];
    SPH_HD void operator()(int64_t i)const {
        T inv[D*D];const bool active=prepare<T,D>(i,fields,counts,inv);
        if(!active) {
            if constexpr(Reverse){for(int k=0;k<6;++k)for(int a=0;a<width<D>(k);++a)outputs[k][i*width<D>(k)+a]=0;}
            else {outputs[0][i]=0;for(int a=0;a<D;++a){outputs[1][i*D+a]=0;outputs[2][i*D+a]=0;}for(int a=0;a<D*D;++a)outputs[3][i*D*D+a]=0;}
            return;
        }
        // Trace only the coefficient algebra; the dense inverse has its own
        // Moore-Penrose product rule, so repeated singular values stay smooth.
        using S=pair_ad::Number<T,Reverse>;
        using Trace=pair_ad::Trace<T>;
        using Storage=std::conditional_t<Reverse,Trace,char>;
        Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
        S m0,m1[D],dm0[D],dm1[D*D],dm2[D*D*D],inverse[D*D],out[1+2*D+D*D];
        auto read=[&](int k,int a){return S::leaf(fields[k][i*width<D>(k)+a],!Reverse&&seeds[k]?seeds[k][i*width<D>(k)+a]:T(0),trace,k,a,true);};
        m0=read(0,0);for(int a=0;a<D;++a){m1[a]=read(1,a);dm0[a]=read(3,a);}
        for(int a=0;a<D*D;++a)dm1[a]=read(4,a);
        for(int a=0;a<D*D*D;++a)dm2[a]=read(5,a);
        T dinv[D*D]={};
        if constexpr(!Reverse)if(seeds[2])small_pinv_jvp<T,D>(fields[2]+i*D*D,inv,seeds[2]+i*D*D,dinv);
        for(int a=0;a<D*D;++a)inverse[a]=S::leaf(inv[a],dinv[a],trace,6,a,true);
        algebra<S,D>(m0,m1,inverse,dm0,dm1,dm2,out);
        if constexpr(Reverse) {
            out[0].seed(seeds[0]?seeds[0][i]:T(0));
            for(int a=0;a<D;++a){out[1+a].seed(seeds[1]?seeds[1][i*D+a]:T(0));out[1+D+a].seed(seeds[2]?seeds[2][i*D+a]:T(0));}
            for(int a=0;a<D*D;++a)out[1+2*D+a].seed(seeds[3]?seeds[3][i*D*D+a]:T(0));
            trace->reverse();T bar[D*D]={},g[D*D];
            for(int k=0;k<6;++k)for(int a=0;a<width<D>(k);++a)outputs[k][i*width<D>(k)+a]=0;
            for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];const T b=trace->nodes[l.node].bar;if(l.slot==6)bar[l.at]+=b;else outputs[l.slot][i*width<D>(l.slot)+l.at]+=b;}
            small_pinv_vjp<T,D>(fields[2]+i*D*D,inv,bar,g);
            for(int a=0;a<D*D;++a)outputs[2][i*D*D+a]=g[a];
        }else {
            outputs[0][i]=out[0].d;for(int a=0;a<D;++a){outputs[1][i*D+a]=out[1+a].d;outputs[2][i*D+a]=out[1+D+a].d;}
            for(int a=0;a<D*D;++a)outputs[3][i*D*D+a]=out[1+2*D+a].d;
        }
    }
};
template<class T,int D>struct InverseRow {
    const T* input;T* output;
    SPH_HD void operator()(int64_t i)const{small_pinv<T,D>(input+i*D*D,T(D)*std::numeric_limits<T>::epsilon(),output+i*D*D);}
};
template<class T,int D,class Launch>void launch_typed(const Tensors& t,const Tensors& o,const Tensors& seeds,int mode,const Launch& launch) {
    if(mode==3){launch(t[0].size(0),InverseRow<T,D>{ptr<T>(t[0]),o[0].mutable_data_ptr<T>()});return;}
    if(mode==0) {
        Row<T,D> row{};for(int k=0;k<6;++k)row.fields[k]=ptr<T>(t[k]);row.counts=ptr<int32_t>(t[6]);
        for(int k=0;k<4;++k)row.outputs[k]=o[k].mutable_data_ptr<T>();launch(t[0].size(0),row);
    }else if(mode==1) {
        ProductRow<T,D,true> row{};for(int k=0;k<6;++k){row.fields[k]=ptr<T>(t[k]);row.outputs[k]=o[k].mutable_data_ptr<T>();}
        row.counts=ptr<int32_t>(t[6]);for(int k=0;k<4;++k)row.seeds[k]=ptr<T>(seeds[k]);launch(t[0].size(0),row);
    }else {
        ProductRow<T,D,false> row{};for(int k=0;k<6;++k){row.fields[k]=ptr<T>(t[k]);row.seeds[k]=ptr<T>(seeds[k]);}
        row.counts=ptr<int32_t>(t[6]);for(int k=0;k<4;++k)row.outputs[k]=o[k].mutable_data_ptr<T>();launch(t[0].size(0),row);
    }
}
template<class T,class Launch>void dimension(const Tensors& t,const Tensors& o,const Tensors& s,int mode,const Launch& launch) {
    switch(t[1].size(1)){case 1:launch_typed<T,1>(t,o,s,mode,launch);break;case 2:launch_typed<T,2>(t,o,s,mode,launch);break;case 3:launch_typed<T,3>(t,o,s,mode,launch);break;}
}
template<class Launch>void dispatch(const Tensors& t,const Tensors& o,const Tensors& s,int mode,const Launch& launch) {
    if(t[0].scalar_type()==ScalarType::Float)dimension<float>(t,o,s,mode,launch);else dimension<double>(t,o,s,mode,launch);
}
}
