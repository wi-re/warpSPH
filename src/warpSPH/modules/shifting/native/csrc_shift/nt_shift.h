#pragma once
#include "kernels/regularization.h"
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "util/directionality.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "kernels/kernel.h"
#include <cmath>
#include <type_traits>
namespace sph_native::frontend::shift {
enum Field{QRho,RRho,Volume,A,B,GradA,GradB,L,QVelocity,RVelocity,FieldCount};
struct Buffers {Tensors fields;Tensor out;double R,W0,rho0,normalization;int exponent;int64_t rowStart;bool volumeWeighted;};
template<class T>SPH_HD T pow(T x,T y){if constexpr(sizeof(T)==4)return ::powf(x,y);else return ::pow(x,y);}
template<class T,int D,int Mode>struct Operator {
    RowArgs<T,D> a;const T *f[FieldCount];T* out;T R,W0,rho0,normalization;int exponent;int64_t rowStart;bool volumeWeighted;
    using Accumulator=std::conditional_t<Mode==2,neighborhood::Maximum<T>,neighborhood::Sums<T,D>>;
    struct Query {int64_t index;crk::Coefficients<T,D,true> correction;};
    SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
    SPH_HD Query prepare(int64_t i)const{return {i,crk::prepare<T,D,true>({f[A],f[B],f[GradA],f[GradB]},i)};}
    SPH_HD Accumulator identity(const Query&)const{return {};}
    SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,Accumulator& sum)const {
        const auto i=q.index;T dx[D];const T radius=warp_compat::displacement(a,i,j,dx),h=a.radius(i,j);
        if constexpr(Mode==2) {
            if(j==i+rowStart||radius>=h)return;
            T dot=T(0);for(int c=0;c<D;++c)dot+=(f[RVelocity][j*D+c]-f[QVelocity][i*D+c])*dx[c];
            const T value=std::abs(dot/(radius+T(1e-14)*a.qh[i]));
            // Match the reference's strict positive first winner; ignore NaNs.
            if(value>T(0))sum.consider(value,int32_t(j));
        }else {
            if constexpr(Mode==0)if(j==i+rowStart||radius>h)return;
            T w,radial;pair_kernel(a,i,j,radius,w,radial);w*=normalization;radial*=normalization*warp_compat::gradient_scale(radius);
            T gradient[D];crk::gradient(q.correction,dx,w,radial,gradient);w=crk::value(q.correction,dx,w);
            if constexpr(Mode==1)if(f[L]) {
                T transformed[D]={};for(int c=0;c<D;++c)for(int k=0;k<D;++k)transformed[c]+=f[L][i*D*D+c*D+k]*gradient[k];
                for(int c=0;c<D;++c)gradient[c]=transformed[c];
            }
            T base=W0;
            if constexpr(Mode==1) {
                const T spacing=pow(a.mass[j]/rho0,T(1)/T(D))/kernel_scale<T,D>(a.kernel);
                base=radial_shape<T,D>(spacing/h,a.kernel).v*sph_native::normalization<T,D>(a.kernel)/power<T,D>(h,D);
            }
            const T tensile=T(1)+R*pow(w/base,T(exponent));
            T weight=T(.5)*a.mass[j]/(f[QRho][i]+f[RRho][j]);
            if constexpr(Mode==1)if(volumeWeighted)weight=f[Volume]?f[Volume][j]:a.mass[j]/f[RRho][j];
            for(int c=0;c<D;++c)sum.values[c]+=(tensile*weight)*gradient[c];
        }
    }
    SPH_HD void finish(const Query& q,const Accumulator& sum)const {
        if constexpr(Mode==2)out[q.index]=sum.value;
        else for(int c=0;c<D;++c)out[q.index*D+c]=sum.values[c];
    }
};
struct Loader{const int32_t* kinds;int direction;
    SPH_HD bool allowed(int64_t j)const{return reference_allowed(kinds[j],direction);}
    SPH_HD int64_t load(int64_t j)const{return j;}
};
template<int Mode,class Executor>struct Rows {
    const Buffers& b;
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        Operator<T,D,Mode> op{};op.a=a;for(int k=0;k<FieldCount;++k)op.f[k]=ptr<T>(b.fields[k]);
        op.out=b.out.mutable_data_ptr<T>();op.R=T(b.R);op.W0=T(b.W0);op.rho0=T(b.rho0);op.normalization=T(b.normalization);
        op.exponent=b.exponent;op.rowStart=b.rowStart;op.volumeWeighted=b.volumeWeighted;
        Executor{}(n,op,Loader{a.rkind,a.direction},a,launch);
    }
};
struct Serial {template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const {
        neighborhood::launch_serial_csr(n,op,loader,a,launch);
    }
};
template<class Executor,class Launch>void dispatch(const Tensors& t,const Buffers& b,int mode,int kernel,int support,int direction,const Launch& launch) {
    switch(mode){case 0:execute(Rows<0,Executor>{b},t,support,direction,6,launch,kernel);break;
        case 1:execute(Rows<1,Executor>{b},t,support,direction,6,launch,kernel);break;
        case 2:execute(Rows<2,Executor>{b},t,support,direction,6,launch,kernel);break;}
}
}
