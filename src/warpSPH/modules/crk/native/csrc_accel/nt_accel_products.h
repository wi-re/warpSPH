#pragma once
#include "nt_accel_rows.h"
#include "nt_accel_scalar.h"
#include "execution/atomic.h"
#include "kernels/warp_derivatives.h"
#include <type_traits>

namespace sph_native::frontend::crk_force {
constexpr int ProductSlots=OUTPUT+FIELDS;
struct ProductBuffers {
    Buffers primal;Tensors bars,directions,gradients;int64_t mask;
    bool jvp,deterministic;
};
template<class T,int D,bool Reverse>struct ProductFields {
    using S=ad::Number<T,Reverse>;
    Fields<T,D> base;ad::Trace<T>* trace;
    const T* directions[ProductSlots]={};int64_t mask;
    SPH_HD S read(int slot,int64_t at)const {
        const T* p=slot<OUTPUT?(slot==QX?base.geometry.qx:slot==RX?base.geometry.rx:
            slot==QH?base.geometry.qh:slot==RH?base.geometry.rh:slot==LO?base.geometry.lo:base.geometry.hi):base.values[slot-OUTPUT];
        if(!p)return S(0);
        const bool active=Reverse?bool(mask&(int64_t(1)<<slot)):directions[slot]!=nullptr;
        return S::leaf(p[at],directions[slot]?directions[slot][at]:T(0),trace,slot,at,active);
    }
    SPH_HD S field(int slot,int64_t at)const{return read(OUTPUT+slot,at);}
    SPH_HD Particle<S,D> load(int64_t i,bool ref)const {
        Particle<S,D> p{};p.index=i;
        p.h=read(ref?RH:QH,i);p.mass=ref?S(0):field(QM,i);
        p.rho=field(ref?RRHO:QRHO,i);p.volume=field(ref?RVOL:QVOL,i);
        p.cs=base.values[ref?RCS:QCS]?field(ref?RCS:QCS,i):S(T(base.parameters.cs));
        p.alpha=base.values[ref?RALPHA:QALPHA]?field(ref?RALPHA:QALPHA,i):S(1);
        p.pressure=base.values[ref?RP:QP]?field(ref?RP:QP,i):S(0);
        if(ref&&base.parameters.mode==1&&!base.parameters.explicit_pressure)p.pressure=S(0);
        p.correction.A=field(ref?RA:QA,i);
        for(int d=0;d<D;++d) {
            p.x[d]=read(ref?RX:QX,i*D+d);
            p.velocity[d]=field(ref?RVEL:QVEL,i*D+d);
            p.correction.B[d]=field(ref?RB:QB,i*D+d);
            p.correction.gradA[d]=field(ref?RGA:QGA,i*D+d);
        }
        for(int d=0;d<D*D;++d) {
            p.jacobian[d]=field(ref?RJAC:QJAC,i*D*D+d);
            p.correction.gradB[d]=field(ref?RGB:QGB,i*D*D+d);
        }
        return p;
    }
    SPH_HD S displacement(const S (&q)[D],const S (&r)[D],S (&dx)[D])const {
        S squared(0);
        for(int d=0;d<D;++d) {
            dx[d]=q[d]-r[d];
            if(base.geometry.periodic[d]) {
                const T length=base.geometry.hi[d]-base.geometry.lo[d],delta=q[d].v-r[d].v;
                const T wrapped=minimum_image_component(q[d].v,r[d].v,length);
                const T winding=std::round((delta-wrapped)/length);
                if(winding!=T(0)) {
                    const S inputs[4]={q[d],r[d],read(LO,d),read(HI,d)};
                    const T partial[4]={T(1),T(-1),winding,-winding};
                    dx[d]=ad::primitive(wrapped,inputs,partial);
                } else dx[d].v=wrapped;
            }
            squared+=dx[d]*dx[d];
        }
        return ad::sqrt(squared);
    }
    SPH_HD void gradient(const crk::Coefficients<S,D,true>& c,const S (&dx)[D],S radius,S h,S (&out)[D])const {
        const T r=radius.v,H=h.v;T w=0,k=0;
        kernel_pair_value<T,D>(r,H,base.geometry.kernel,w,k);k*=warp_compat::gradient_scale(r);
        const T norm=T(base.parameters.normalization);w*=norm;k*=norm;
        S inputs[D+1];for(int d=0;d<D;++d)inputs[d]=dx[d];inputs[D]=h;
        T dw[D+1]={},dg[D][D+1]={};
        T raw_dx[D],raw_w=0,raw_g[D]={},wx[D]={},wh=0,gx[D*D]={},gh[D]={};
        for(int d=0;d<D;++d)raw_dx[d]=dx[d].v;
        warp_compat::kernel_derivatives<T,D>(raw_dx,r,H,base.geometry.kernel,raw_w,raw_g,wx,wh,gx,gh);
        dw[D]=norm*wh;
        for(int a=0;a<D;++a) {
            dw[a]=norm*wx[a];dg[a][D]=norm*gh[a];
            for(int b=0;b<D;++b)dg[a][b]=norm*gx[a*D+b];
        }
        const S W=ad::primitive(w,inputs,dw),poly=crk::polynomial(c,dx),Aw=c.A*W;
        for(int d=0;d<D;++d) {
            const S G=ad::primitive(k*dx[d].v,inputs,dg[d]);
            S product(0);for(int b=0;b<D;++b)product+=c.gradB[d*D+b]*dx[b];
            out[d]=Aw*c.B[d]+(c.A*poly)*G+(poly*W)*c.gradA[d]+Aw*product;
        }
    }
    SPH_HD bool has_renorm()const{return base.has_renorm();}
    SPH_HD S renorm(int64_t i,int k)const{return field(L,i*D*D+k);}
    SPH_HD T scale()const{return base.scale();}
    const Parameters& parameters;
};
template<class T,int D,class Sources,bool Reverse>struct ProductRow {
    Fields<T,D> f;Sources sources;const T* bars[4];T* out[4];T* gradients[ProductSlots];
    const T* directions[ProductSlots];int64_t mask,rows;bool deterministic;
    SPH_HD T bar(int k,int64_t at)const{return bars[k]?bars[k][at]:T(0);}
    SPH_HD void add(int slot,int64_t at,T v)const {
        if(deterministic)gradients[slot][at]+=v;else add_atomic(gradients[slot]+at,v);
    }
    SPH_HD void row(int64_t i)const {
        const auto& p=f.parameters;const auto& a=f.geometry;
        if(p.mode==0&&!query_allowed(a.qkind[i],a.direction))return;
        // Storage writes are ancillary to the scalar return, as in Warp's
        // StateAwareWarpFunction. A non-reducing call has an identically zero rate.
        if(p.mode==1&&!p.reduce)return;
        T sum[D+1]={};
        sources.each(i,0,1,[&](neighborhood::Neighbor edge){
            const int64_t j=edge.reference;
            if(p.mode==0&&!reference_allowed(a.rkind[j],a.direction))return;
            // Forward products need no trace allocation; reverse trace lifetime
            // ends at this edge, so memory does not grow with the CSR.
            using Trace=ad::Trace<T>;
            using Storage=std::conditional_t<Reverse,Trace,char>;
            Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
            ProductFields<T,D,Reverse> env{f,trace,{},mask,p};
            for(int k=0;k<ProductSlots;++k)env.directions[k]=directions[k];
            using S=typename ProductFields<T,D,Reverse>::S;
            const auto q=env.load(i,false),r=env.load(j,true);
            const auto pair_result=pair(env,q,r);
            if(p.mode==0) {
                for(int d=0;d<D;++d) {
                    const auto total=pair_result.pressure[d]+pair_result.viscosity[d];
                    if constexpr(Reverse) {
                        total.seed(bar(0,i*D+d));
                        if(p.retain){pair_result.pressure[d].seed(bar(1,edge.edge*D+d));pair_result.viscosity[d].seed(bar(2,edge.edge*D+d));}
                    } else {
                        sum[d]+=total.d;
                        if(p.retain){out[1][edge.edge*D+d]=pair_result.pressure[d].d;out[2][edge.edge*D+d]=pair_result.viscosity[d].d;}
                    }
                }
                if constexpr(Reverse)pair_result.heating.seed(bar(3,i));else sum[D]+=pair_result.heating.d;
            } else {
                const int64_t global=i+p.row_start;
                S estimated(0);
                for(int d=0;d<D;++d)estimated+=(env.field(HALF,j*D+d)-env.field(HALF,global*D+d))*(pair_result.pressure[d]+pair_result.viscosity[d]);
                estimated=q.mass*estimated*env.field(DT,0);
                const S gi=f.values[QGAMMA]?env.field(QGAMMA,i):S(T(p.gamma));
                const S gj=f.values[RGAMMA]?env.field(RGAMMA,j):S(T(p.gamma));
                S fraction=entropy_fraction(q.pressure,q.rho,gi,env.field(RP,j),r.rho,gj,estimated);
                if(gi!=gi||gj!=gj)fraction=S(T(NAN));
                S energy(0);
                for(int d=0;d<D;++d) {
                    const S weighted=S(T(p.weight))*(fraction*(pair_result.pressure[d]+pair_result.viscosity[d]));
                    energy+=(env.field(FINAL_HALF,j*D+d)-env.field(FINAL_HALF,global*D+d))*weighted;
                }
                if constexpr(Reverse)energy.seed(bar(3,i));else sum[D]+=energy.d;
            }
            if constexpr(Reverse) {
                trace->reverse();
                for(int k=0;k<trace->inputs;++k){const auto leaf=trace->leaves[k];add(leaf.slot,leaf.at,trace->nodes[leaf.node].bar);}
            }
        });
        if constexpr(!Reverse){if(p.mode==0)for(int d=0;d<D;++d)out[0][i*D+d]=sum[d];out[3][i]=sum[D];}
    }
    SPH_HD void operator()(int64_t i)const {
        if(deterministic&&Reverse){for(int64_t q=0;q<rows;++q)row(q);}else row(i);
    }
};
struct ProductRows {
    const ProductBuffers& b;
    template<class T,int D,class Launch,class Source,bool Reverse>
    void launch_source(int64_t n,RowArgs<T,D> a,const Launch& launch,Source source)const {
        ProductRow<T,D,Source,Reverse> row{};row.f.geometry=a;row.f.parameters=b.primal.parameters;
        for(int k=0;k<FIELDS;++k)row.f.values[k]=ptr<T>(b.primal.fields[k]);
        for(int k=0;k<4;++k){row.bars[k]=ptr<T>(b.bars[k]);row.out[k]=!Reverse?b.primal.outputs[k].mutable_data_ptr<T>():nullptr;}
        for(int k=0;k<ProductSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
        row.sources=source;row.rows=n;row.mask=b.mask;row.deterministic=b.deterministic;
        launch(b.deterministic&&Reverse?1:n,row);
    }
    template<class T,int D,class Launch>
    void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        if(a.neighbors.wide) {
            auto source=neighborhood::csr_view<int64_t>(a);
            if(b.jvp)launch_source<T,D,Launch,decltype(source),false>(n,a,launch,source);
            else launch_source<T,D,Launch,decltype(source),true>(n,a,launch,source);
        } else {
            auto source=neighborhood::csr_view<int32_t>(a);
            if(b.jvp)launch_source<T,D,Launch,decltype(source),false>(n,a,launch,source);
            else launch_source<T,D,Launch,decltype(source),true>(n,a,launch,source);
        }
    }
};
}
