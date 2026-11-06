#pragma once
#include "kernels/regularization.h"
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "crk/native/csrc_correction/nt_correction.h"
namespace sph_native::frontend::material_density {
struct Buffers{Tensor masses,volumes,A,B,qids,rids;int policy;};
template<class T,int D>struct Operator {
    RowArgs<T,D> a;
    const T *masses,*volumes,*A,*B;
    const int32_t *qids,*rids;
    int policy;
    struct Query{int64_t index;crk::Coefficients<T,D,false> correction;};
    SPH_HD bool allowed(int64_t)const{return true;}
    SPH_HD Query prepare(int64_t i)const{return {i,crk::prepare<T,D,false>({A,B,nullptr,nullptr},i)};}
    SPH_HD neighborhood::Sums<T,2> identity(const Query&)const{return {};}
    struct Pair{T dx[D],radius,base,w,mass,volume,polynomial;bool same;};
    SPH_HD Pair pair(const Query& q,int64_t j)const {
        Pair p{};p.same=qids[q.index]==rids[j];
        p.radius=warp_compat::displacement(a,q.index,j,p.dx);
        p.base=pair_kernel_value(a,q.index,j,p.radius);p.w=p.base;
        p.mass=a.mass[j];p.volume=volumes[j];p.polynomial=T(1);
        if(policy==2){p.polynomial=crk::polynomial(q.correction,p.dx);p.w=crk::value(q.correction,p.dx,p.base);if(!p.same)p.mass=masses[q.index];}
        return p;
    }
    SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,2>& out)const {
        if(policy==1&&qids[q.index]!=rids[j])return;
        const auto p=pair(q,j);
        out.values[0]+=p.mass*p.volume*p.w;out.values[1]+=p.volume*p.volume*p.w;
    }
    SPH_HD void finish(const Query& q,const neighborhood::Sums<T,2>& out)const {
        a.output[q.index]=out.values[1]!=T(0)?out.values[0]/out.values[1]:T(0);
    }
};
struct Loader {
    SPH_HD bool allowed(int64_t)const{return true;}
    SPH_HD int64_t load(int64_t j)const{return j;}
};
template<class Executor>struct Rows {
    const Buffers& b;
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        Executor{}(n,Operator<T,D>{a,ptr<T>(b.masses),ptr<T>(b.volumes),ptr<T>(b.A),ptr<T>(b.B),
            ptr<int32_t>(b.qids),ptr<int32_t>(b.rids),b.policy},Loader{},a,launch);
    }
};
struct Serial {
    template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const {
        neighborhood::launch_serial_csr(n,op,loader,a,launch);
    }
};
}
