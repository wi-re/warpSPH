#pragma once
#include "modules/crk/native/csrc_accel/nt_accel_pair.h"
#include "execution/dispatch.h"
namespace sph_native::frontend::balance {
enum Field{QM,QRHO,RRHO,QV,RV,QU,RU,QP,RP,AP,AV,DT,GAMMA,QG,RG,FIELDS};
template<class T,int D,class Reader>SPH_HD T fraction(const Reader& f,int64_t i,int64_t j,neighborhood::Neighbor edge,int scheme) {
    using std::abs;
    using crk_force::minimum;using crk_force::maximum;
    const T mi=f.field(QM,i),mj=f.mass(j),ui=f.field(QU,i),uj=f.field(RU,j),du=uj-ui;
    T work=T(0);for(int d=0;d<D;++d)work+=(f.field(RV,j*D+d)-f.field(QV,i*D+d))*(f.field(AP,edge.edge*D+d)+f.field(AV,edge.edge*D+d));
    work=mi*work*f.field(DT,0);T fraction=T(.5);
    const T sign=work>=T(0)?T(1):T(-1);
    if(scheme==1) {
        const T pi=f.field(QP,i)/(f.field(QRHO,i)*f.field(QRHO,i));
        fraction=pi/(pi+f.field(RP,j)/(f.field(RRHO,j)*f.field(RRHO,j)));
    } else if(scheme>=2&&scheme<=4) {
        const T smooth=T(.5)*(T(1)+du*sign/(abs(du)+T(1)/(T(1)+abs(du))));
        if(scheme==2)fraction=smooth;
        else {
        const T A=work/(du+T(1e-14)),B=A/(A>=T(0)?mi:mj);
        const T t1=maximum(T(0),B>=T(0)?T(1):T(-1));
        const T t2=mi/(work+T(1e-14))*((work+mi*ui+mj*uj)/(mi+mj)-ui);
        const T monotone=abs(B)<=T(1)?t1:t2;
        if(scheme==3)fraction=monotone;
        else {const T chi=abs(du)/(abs(ui)+abs(uj)+T(1e-14));fraction=chi*monotone+(T(1)-chi)*smooth;}
        }
    } else if(scheme==5) {
        const T gi=f.has(QG)?f.field(QG,i):f.field(GAMMA,0),gj=f.has(RG)?f.field(RG,j):f.field(GAMMA,0);
        fraction=(gi!=gi||gj!=gj)?T(NAN):crk_force::entropy_fraction(f.field(QP,i),f.field(QRHO,i),gi,f.field(RP,j),f.field(RRHO,j),gj,work);
    }
    return fraction;
}
template<class T,int D>struct Operator {
    RowArgs<T,D> a;
    const T* f[FIELDS];T* output;int scheme;
    SPH_HD T field(int k,int64_t at)const{return f[k][at];}
    SPH_HD T mass(int64_t at)const{return a.mass[at];}
    SPH_HD bool has(int k)const{return f[k]!=nullptr;}
    SPH_HD int64_t prepare(int64_t i)const{return i;}
    SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
    SPH_HD neighborhood::Sums<T,1> identity(int64_t)const{return {};}
    SPH_HD void interact(int64_t i,int64_t j,neighborhood::Neighbor edge,neighborhood::Sums<T,1>&)const {
        output[edge.edge]=fraction<T,D>(*this,i,j,edge,scheme);
    }
    SPH_HD void finish(int64_t,const neighborhood::Sums<T,1>&)const{}
};
template<class T,int D>struct Loader {
    RowArgs<T,D> a;
    SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}
    SPH_HD int64_t load(int64_t j)const{return j;}
};
struct Buffers{Tensors fields;Tensor output;int scheme;};
template<class Executor>struct Rows {
    const Buffers& b;
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        Operator<T,D> op{};op.a=a;op.output=b.output.mutable_data_ptr<T>();op.scheme=b.scheme;
        for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);
        Executor{}(n,op,Loader<T,D>{a},a,launch);
    }
};
struct Serial {
    template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const {
        neighborhood::launch_serial_csr(n,op,loader,a,launch);
    }
};
}
