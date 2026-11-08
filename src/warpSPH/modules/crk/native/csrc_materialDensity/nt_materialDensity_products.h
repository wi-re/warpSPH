#pragma once
#include "nt_materialDensity.h"
#include "execution/atomic.h"
#include "kernels/warp_derivatives.h"
namespace sph_native::frontend::material_density {
constexpr int Slots=OUTPUT+6;
struct Products{Buffers primal;Tensor bar,output;Tensors directions,gradients;int64_t mask;bool jvp,deterministic;};
template<class T,int D,class Sources,bool Reverse>struct ProductRow {
    Operator<T,D> op;Sources sources;const T* bar;T* output;
    const T* directions[Slots];T* gradients[Slots];int64_t mask,rows;bool deterministic;
    SPH_HD void contribute(int slot,int64_t at,T value,T& tangent)const {
        if constexpr(Reverse) {
            if(!(mask&(int64_t(1)<<slot)))return;
            if(deterministic)gradients[slot][at]+=value;else add_atomic(gradients[slot]+at,value);
        }else if(directions[slot])tangent+=directions[slot][at]*value;
    }
    SPH_HD void row(int64_t i)const {
        const auto q=op.prepare(i);neighborhood::Sums<T,2> sums{};
        sources.each(i,0,1,[&](neighborhood::Neighbor e){op.interact(q,e.reference,e,sums);});
        const T numerator=sums.values[0],denominator=sums.values[1];T tangent=0;
        if(denominator==T(0)){if constexpr(!Reverse)output[i]=T(0);return;}
        const T seed=Reverse?(bar?bar[i]:T(0)):T(1),bn=seed/denominator,bd=-(bn*(numerator/denominator));
        sources.each(i,0,1,[&](neighborhood::Neighbor e){
            const int64_t j=e.reference;
            if(op.policy==1&&op.qids[i]!=op.rids[j])return;
            const auto p=op.pair(q,j);
            const T gw=bn*p.mass*p.volume+bd*p.volume*p.volume;
            const T gm=bn*p.volume*p.w,gv=bn*p.mass*p.w+T(2)*bd*p.volume*p.w;
            contribute(op.policy==2&&!p.same?OUTPUT:MASS,op.policy==2&&!p.same?i:j,gm,tangent);
            contribute(OUTPUT+1,j,gv,tangent);
            T base_bar=gw;
            if(op.policy==2) {
                base_bar=gw*q.correction.A*p.polynomial;
                contribute(OUTPUT+2,i,gw*p.polynomial*p.base,tangent);
                for(int d=0;d<D;++d)contribute(OUTPUT+3,i*D+d,gw*q.correction.A*p.base*p.dx[d],tangent);
            }
            T w=0,g[D]={},wx[D]={},wh=0,gx[D*D]={},gh[D]={};
            warp_compat::kernel_derivatives<T,D>(p.dx,p.radius,op.a.rh[j],op.a.kernel,w,g,wx,wh,gx,gh);
            contribute(RH,j,base_bar*wh,tangent);
            for(int d=0;d<D;++d) {
                const T dx_bar=base_bar*wx[d]+(op.policy==2?gw*q.correction.A*p.base*q.correction.B[d]:T(0));
                contribute(QX,i*D+d,dx_bar,tangent);contribute(RX,j*D+d,-dx_bar,tangent);
                if(op.a.periodic[d]) {
                    const T length=op.a.hi[d]-op.a.lo[d],raw=op.a.qx[i*D+d]-op.a.rx[j*D+d];
                    const T winding=std::round((raw-p.dx[d])/length);
                    if(winding!=T(0)){contribute(LO,d,winding*dx_bar,tangent);contribute(HI,d,-winding*dx_bar,tangent);}
                }
            }
        });
        if constexpr(!Reverse)output[i]=tangent;
    }
    SPH_HD void operator()(int64_t i)const{if(deterministic&&Reverse){for(int64_t q=0;q<rows;++q)row(q);}else row(i);}
};
struct ProductRows {
    const Products& b;
    template<class T,int D,class Source,class Launch,bool Reverse>
    void source(int64_t n,RowArgs<T,D> a,const Launch& launch,Source sources)const {
        const auto& v=b.primal;
        ProductRow<T,D,Source,Reverse> row{};
        row.op={a,ptr<T>(v.masses),ptr<T>(v.volumes),ptr<T>(v.A),ptr<T>(v.B),ptr<int32_t>(v.qids),ptr<int32_t>(v.rids),v.policy};
        row.sources=sources;row.bar=ptr<T>(b.bar);row.output=b.output.defined()?b.output.mutable_data_ptr<T>():nullptr;
        row.rows=n;row.mask=b.mask;row.deterministic=b.deterministic;
        for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
        launch(Reverse&&b.deterministic?1:n,row);
    }
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        if(a.neighbors.wide) {
            auto csr=neighborhood::csr_view<int64_t>(a);
            if(b.jvp)source<T,D,decltype(csr),Launch,false>(n,a,launch,csr);else source<T,D,decltype(csr),Launch,true>(n,a,launch,csr);
        }else {
            auto csr=neighborhood::csr_view<int32_t>(a);
            if(b.jvp)source<T,D,decltype(csr),Launch,false>(n,a,launch,csr);else source<T,D,decltype(csr),Launch,true>(n,a,launch,csr);
        }
    }
};
}
