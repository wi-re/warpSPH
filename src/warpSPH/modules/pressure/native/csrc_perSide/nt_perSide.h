#pragma once
#include "kernels/regularization.h"
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "util/directionality.h"
namespace sph_native::frontend::per_side {
struct Buffers{Tensors fields,outputs;int64_t start;};
template<class T,int D>struct Operator {
    RowArgs<T,D> a;const T *qrho,*rrho,*qv,*rv,*qp,*rp,*qo,*ro;T *acceleration,*rate;int64_t start;
    struct Query{int64_t i;T factor;};
    SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
    SPH_HD Query prepare(int64_t i)const{return {i,qp[i]/((qo?qo[i]:T(1))*qrho[i]*qrho[i])};}
    SPH_HD neighborhood::Sums<T,D+1> identity(const Query&)const{return {};}
    SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,D+1>& sum)const {
        if(q.i+start==j)return;
        T dx[D],wi,gi,wj,gj;const T radius=warp_compat::displacement(a,q.i,j,dx);
        kernel_pair_value<T,D>(radius,a.qh[q.i],a.kernel,wi,gi);
        kernel_pair_value<T,D>(radius,a.rh[j],a.kernel,wj,gj);
        gi*=warp_compat::gradient_scale(radius);gj*=warp_compat::gradient_scale(radius);
        const T fj=rp[j]/((ro?ro[j]:T(1))*rrho[j]*rrho[j]);
        T work=T(0);
        for(int d=0;d<D;++d) {
            const T grad_i=gi*dx[d],grad_j=gj*dx[d];
            sum.values[d]-=a.mass[j]*(q.factor*grad_i+fj*grad_j);
            work+=(qv[q.i*D+d]-rv[j*D+d])*grad_i;
        }
        sum.values[D]+=a.mass[j]*work;
    }
    SPH_HD void finish(const Query& q,const neighborhood::Sums<T,D+1>& sum)const {
        for(int d=0;d<D;++d)acceleration[q.i*D+d]=sum.values[d];
        rate[q.i]=q.factor*sum.values[D];
    }
};
template<class T,int D>struct Loader {
    RowArgs<T,D> a;
    SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}
    SPH_HD int64_t load(int64_t j)const{return j;}
};
template<class Executor>struct Rows {
    const Buffers& b;
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        const auto& f=b.fields;
        Operator<T,D> op{a,ptr<T>(f[0]),ptr<T>(f[1]),ptr<T>(f[2]),ptr<T>(f[3]),ptr<T>(f[4]),ptr<T>(f[5]),ptr<T>(f[6]),ptr<T>(f[7]),
            b.outputs[0].mutable_data_ptr<T>(),b.outputs[1].mutable_data_ptr<T>(),b.start};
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
