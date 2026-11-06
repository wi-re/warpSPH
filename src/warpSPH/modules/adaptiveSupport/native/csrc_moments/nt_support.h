#pragma once
#include "native/csrc/grid.h"
#include "kernels/regularization.h"
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/kernel.h"
#include "util/directionality.h"
#include <cmath>
namespace sph_native::frontend::support {
template<class T>SPH_HD T pow(T x,T y) {if constexpr(sizeof(T)==4)return ::powf(x,y);else return ::pow(x,y);}
struct Buffers{Tensors fields,outputs;int mode;bool weighted,tabulated;double step,normalization;Tensors grid;double width;int radius;};
template<class T,int D>struct Operator {
    RowArgs<T,D> a;const T *qm,*qrho,*rrho,*coeff;const int32_t *qids,*rids;
    T *out[4];bool cached=false;int mode;bool weighted,tabulated;int64_t segments;T step,normalization;
    using Accumulator=neighborhood::Sums<T,2>;
    struct Query {int64_t index;T dh,scale,grad_scale;};
    SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
    SPH_HD Query prepare(int64_t i)const {
        const T h=a.qh[i];
        return {i,mode==0?-h/(qrho[i]*T(D)):T(0),T(1)/pow(h,-T(D)),T(1)/pow(h,-T(D+1))};
    }
    SPH_HD Accumulator identity(const Query&)const{return {};}
    SPH_HD T derivative(T radius,T h)const {
        if(h<=T(0)||radius>h)return T(0);
        const auto f=radial_shape<T,D>(radius/h,a.kernel);
        return -normalization*normalization_constant(h)*(T(D)*h*f.v+radius*f.d1);
    }
    SPH_HD T normalization_constant(T h)const{return sph_native::normalization<T,D>(a.kernel)/power<T,D>(h,D+2);}
    SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,Accumulator& sum)const {
        const int64_t i=q.index;T dx[D];const T radius=warp_compat::displacement(a,i,j,dx);
        if(mode==0) {
            T derivative_h=derivative(radius,a.radius(i,j));
            if(a.support==15)derivative_h=(derivative(radius,a.qh[i])+derivative(radius,a.rh[j]))/T(2);
            sum.values[0]+=q.dh*a.mass[j]*derivative_h;return;
        }
        T w,radial;pair_kernel(a,i,j,radius,w,radial);
        w*=normalization;radial*=normalization*warp_compat::gradient_scale(radius);
        T weight=T(1);
        if(weighted&&qids[i]!=rids[j])weight=a.mass[j]*qrho[i]/(qm[i]*rrho[j]);
        sum.values[0]+=weight*(q.scale*w);
        T length2=T(0);for(int c=0;c<D;++c){const T g=radial*dx[c];length2+=g*g;}
        T moment=q.grad_scale*scalar_sqrt(length2);
        if(tabulated) {
            moment=T(0);
            if(radius>T(0)) {
                const T x=radius/a.qh[i];
                if(x<T(1)) {
                    int64_t at=int64_t(x/step);at=at<0?0:at>=segments?segments-1:at;at*=3;
                    moment=std::abs(coeff[at]+(coeff[at+1]+coeff[at+2]*x)*x);
                }
            }
        }
        sum.values[1]+=weight*moment;
    }
    SPH_HD void finish(const Query& q,const Accumulator& sum)const {
        if(!allowed(q.index)){out[0][q.index]=T(0);if(mode!=0)out[1][q.index]=T(0);if(cached){out[2][q.index]=T(0);out[3][q.index]=T(0);}return;}
        if(mode==0)out[0][q.index]=T(1)-sum.values[0];
        else {out[0][q.index]=pow(sum.values[0],T(1)/T(D));out[1][q.index]=pow(sum.values[1],T(1)/T(D));
            if(cached){out[2][q.index]=sum.values[0];out[3][q.index]=sum.values[1];}}
    }
};
struct Loader{const int32_t* kinds;int direction;
    SPH_HD bool allowed(int64_t j)const{return reference_allowed(kinds[j],direction);}
    SPH_HD int64_t load(int64_t j)const{return j;}
};
template<class Executor>struct Rows {
    const Buffers& b;
    template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        Operator<T,D> op{};op.a=a;op.qm=ptr<T>(b.fields[0]);op.qrho=ptr<T>(b.fields[1]);op.rrho=ptr<T>(b.fields[2]);
        op.qids=ptr<int32_t>(b.fields[3]);op.rids=ptr<int32_t>(b.fields[4]);op.coeff=ptr<T>(b.fields[5]);
        op.segments=b.fields[5].defined()?b.fields[5].numel()/3:0;op.step=T(b.step);op.normalization=T(b.normalization);
        op.cached=b.outputs.size()==4;op.mode=b.mode;op.weighted=b.weighted;op.tabulated=b.tabulated;
        for(int k=0;k<int(b.outputs.size());++k)op.out[k]=b.outputs[k].mutable_data_ptr<T>();
        Executor{}(n,op,Loader{a.rkind,a.direction},a,launch,b.grid,b.width,b.radius);
    }
};
using Serial=grid::Serial;
}
