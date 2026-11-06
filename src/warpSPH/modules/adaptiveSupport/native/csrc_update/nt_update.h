#pragma once
#include "execution/dispatch.h"
#include <cmath>

namespace sph_native::frontend::owen_update {
// One numerical definition for CPU/CUDA/HIP. Search indices are discrete;
// interpolation is double, followed by the moment and support dtype casts.
template<class T, class P> struct Evaluation {
    int64_t left;
    double numerator, denominator, alpha_raw, alpha, y0, y1;
    T nh, s, a, factor, raw, lower, upper, result;
};
template<class T, class P>
SPH_HD Evaluation<T,P> evaluate(P psi,T h,const double* knots,const double* values,
                              int64_t size,T target,T minimum,T maximum) {
    const double x=double(psi);
    int64_t lo=0,hi=size;
    while(lo<hi) {
        const int64_t mid=lo+(hi-lo)/2;
        if(!(x<knots[mid]))lo=mid+1;
        else hi=mid;
    }
    int64_t left=lo-1;
    if(left<0)left=0;
    if(left>size-2)left=size-2;
    const double numerator=x-knots[left],denominator=knots[left+1]-knots[left];
    const double alpha_raw=numerator/denominator;
    const double alpha=alpha_raw<0.?0.:alpha_raw>1.?1.:alpha_raw;
    const double y0=values[left],y1=values[left+1];
    const T nh=T(P(y0*(1.-alpha)+y1*alpha)),s=target/nh;
    const T a=T(.4)*(T(1)+(s>=T(1)?std::pow(s,T(-3)):s*s));
    const T factor=T(1)-a+a*s,raw=factor*h;
    const T lower=minimum*T(.25),upper=maximum*T(4);
    T result=raw<lower?lower:raw;
    result=result>upper?upper:result;
    // Tensor clamp propagates NaN bounds; comparisons alone would mask them.
    if(lower!=lower)result=lower;
    if(upper!=upper)result=upper;
    return {left,numerator,denominator,alpha_raw,alpha,y0,y1,nh,s,a,factor,raw,lower,upper,result};
}
template<class T,class P>struct Row {
    const P* psi;
    const T *supports,*minimum,*maximum,*device_target;
    const double *knots,*values;
    T* out;
    int64_t size;
    T target;
    SPH_HD void operator()(int64_t i)const {
        out[i]=evaluate<T,P>(psi[i],supports[i],knots,values,size,
            device_target?*device_target:target,*minimum,*maximum).result;
    }
};
template<class T,class P,class Launch>
void typed(const Tensors& f,const Tensor& out,double target,const Launch& launch) {
    launch(out.numel(),Row<T,P>{ptr<P>(f[0]),ptr<T>(f[1]),ptr<T>(f[4]),ptr<T>(f[5]),
        f.size()==7?ptr<T>(f[6]):nullptr,ptr<double>(f[2]),ptr<double>(f[3]),
        out.mutable_data_ptr<T>(),f[2].numel(),T(target)});
}
template<class T,class Launch>
void precision(const Tensors& f,const Tensor& out,double target,const Launch& launch) {
    if(f[0].scalar_type()==ScalarType::Float)typed<T,float>(f,out,target,launch);
    else typed<T,double>(f,out,target,launch);
}
template<class Launch>
void dispatch(const Tensors& f,const Tensor& out,double target,const Launch& launch) {
    if(out.scalar_type()==ScalarType::Float)precision<float>(f,out,target,launch);
    else precision<double>(f,out,target,launch);
}

template<class T>SPH_HD T direction(const T* p,int64_t i=0){return p?p[i]:T(0);}

template<class T,class P>struct VjpRow {
    const P* psi;
    const T *h,*minimum,*maximum,*target,*bar;
    const double *knots,*values;
    double* out;
    int64_t* indices;
    int64_t size;
    SPH_HD void operator()(int64_t i)const {
        const auto e=evaluate<T,P>(psi[i],h[i],knots,values,size,*target,*minimum,*maximum);
        const T incoming=bar[i];
        const T graw=e.raw>=e.lower&&e.raw<=e.upper?incoming:T(0);
        const T gmin=e.raw<e.lower&&e.lower<e.upper?incoming:T(0);
        const T gmax=e.raw>e.upper||e.upper<e.lower?incoming:T(0);
        const T gh=graw*e.factor,gfactor=graw*h[i];
        const T ga=-gfactor+gfactor*e.s;
        const T grow=e.s>=T(1)?ga*T(.4):T(0);
        const T shrink=e.s>=T(1)?T(0):ga*T(.4);
        const T gs=gfactor*e.a+grow*(T(-3)*std::pow(e.s,T(-4)))+shrink*(T(2)*e.s);
        const T gnh=-(gs*(*target/e.nh))/e.nh;
        const T gt=gs/e.nh;
        const double gn=double(P(gnh));
        const double galpha=-gn*e.y0+gn*e.y1;
        const double gr=e.alpha_raw>=0.&&e.alpha_raw<=1.?galpha:0.;
        const double gnum=gr/e.denominator;
        const double gden=-(gr*(e.numerator/e.denominator))/e.denominator;
        const int64_t at=i*9;
        out[at]=double(P(gnum));out[at+1]=double(gh);
        out[at+2]=-gnum-gden;out[at+3]=gden;
        out[at+4]=gn*(1.-e.alpha);out[at+5]=gn*e.alpha;
        out[at+6]=double(gmin*T(.25));out[at+7]=double(gmax*T(4));out[at+8]=double(gt);
        indices[i]=e.left;
    }
};
template<class T,class P>struct JvpRow {
    const P *psi,*dpsi;
    const T *h,*minimum,*maximum,*target,*dh,*dmin,*dmax,*dt;
    const double *knots,*values,*dk,*dv;
    T* out;
    int64_t size;
    SPH_HD void operator()(int64_t i)const {
        const auto e=evaluate<T,P>(psi[i],h[i],knots,values,size,*target,*minimum,*maximum);
        const double dk0=direction(dk,e.left),dk1=direction(dk,e.left+1);
        const double dr=((double(direction(dpsi,i))-dk0)
            -(e.numerator/e.denominator)*(dk1-dk0))/e.denominator;
        const double da=e.alpha_raw<0.||e.alpha_raw>1.?0.:dr;
        const double dn=direction(dv,e.left)*(1.-e.alpha)-e.y0*da
            +direction(dv,e.left+1)*e.alpha+e.y1*da;
        const T dnh=T(P(dn));
        const T ds=(direction(dt)-e.s*dnh)/e.nh;
        const T da_relax=T(.4)*(e.s>=T(1)?T(-3)*std::pow(e.s,T(-4))*ds:T(2)*e.s*ds);
        const T dfactor=-da_relax+da_relax*e.s+e.a*ds;
        T tangent=dfactor*h[i]+e.factor*direction(dh,i);
        // Torch clamp JVP chooses bounds via strict comparisons. Its behavior
        // at equal/inverted bounds and NaNs differs from the reverse rule.
        if(e.raw>e.upper)tangent=direction(dmax)*T(4);
        if(e.raw<e.lower)tangent=direction(dmin)*T(.25);
        if(e.lower>e.upper)tangent=direction(dmax)*T(4);
        out[i]=tangent;
    }
};

template<class T,class P,class Launch>
void vjp_typed(const Tensors& f,const Tensor& bar,const Tensors& out,const Launch& launch) {
    launch(f[1].numel(),VjpRow<T,P>{ptr<P>(f[0]),ptr<T>(f[1]),ptr<T>(f[4]),
        ptr<T>(f[5]),ptr<T>(f[6]),ptr<T>(bar),ptr<double>(f[2]),ptr<double>(f[3]),
        out[0].mutable_data_ptr<double>(),out[1].mutable_data_ptr<int64_t>(),f[2].numel()});
}
template<class T,class P,class Launch>
void jvp_typed(const Tensors& f,const OptionalTensors& d,const Tensor& out,const Launch& launch) {
    auto p=[&](int k){return d[k]?ptr<T>(*d[k]):nullptr;};
    launch(f[1].numel(),JvpRow<T,P>{ptr<P>(f[0]),d[0]?ptr<P>(*d[0]):nullptr,
        ptr<T>(f[1]),ptr<T>(f[4]),ptr<T>(f[5]),ptr<T>(f[6]),p(1),p(4),p(5),p(6),
        ptr<double>(f[2]),ptr<double>(f[3]),d[2]?ptr<double>(*d[2]):nullptr,
        d[3]?ptr<double>(*d[3]):nullptr,out.mutable_data_ptr<T>(),f[2].numel()});
}
template<class T,class Launch>
void vjp_precision(const Tensors& f,const Tensor& bar,const Tensors& out,const Launch& launch) {
    if(f[0].scalar_type()==ScalarType::Float)vjp_typed<T,float>(f,bar,out,launch);
    else vjp_typed<T,double>(f,bar,out,launch);
}
template<class Launch>
void vjp_dispatch(const Tensors& f,const Tensor& bar,const Tensors& out,const Launch& launch) {
    if(f[1].scalar_type()==ScalarType::Float)vjp_precision<float>(f,bar,out,launch);
    else vjp_precision<double>(f,bar,out,launch);
}
template<class T,class Launch>
void jvp_precision(const Tensors& f,const OptionalTensors& d,const Tensor& out,const Launch& launch) {
    if(f[0].scalar_type()==ScalarType::Float)jvp_typed<T,float>(f,d,out,launch);
    else jvp_typed<T,double>(f,d,out,launch);
}
template<class Launch>
void jvp_dispatch(const Tensors& f,const OptionalTensors& d,const Tensor& out,const Launch& launch) {
    if(f[1].scalar_type()==ScalarType::Float)jvp_precision<float>(f,d,out,launch);
    else jvp_precision<double>(f,d,out,launch);
}
}
