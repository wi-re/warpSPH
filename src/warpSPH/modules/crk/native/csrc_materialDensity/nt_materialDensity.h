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
    SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,2>& out)const {
        const bool same=qids[q.index]==rids[j];
        if(policy==1&&!same)return;
        T dx[D];const T radius=warp_compat::displacement(a,q.index,j,dx);
        T w=pair_kernel_value(a,q.index,j,radius);
        T mass=a.mass[j];
        if(policy==2){w=crk::value(q.correction,dx,w);if(!same)mass=masses[q.index];}
        out.values[0]+=mass*volumes[j]*w;out.values[1]+=volumes[j]*volumes[j]*w;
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
