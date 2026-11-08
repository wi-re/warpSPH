#pragma once
#include "math/pair_ad.h"
namespace sph_native::frontend::pesph_sums {
// Warp 1.17 adj_div uses the saved quotient: bar_a += bar/b;
// bar_b -= bar*ret/b. Keeping its arithmetic is observable in the finite
// support bar of viscosity's cancelling 1/q terms near the norm floor.
// This private trace leaves already-qualified shared pair products unchanged.
template<class T,int Capacity>struct QuotientTrace:pair_ad::Trace<T,Capacity>{
 unsigned char quotient[Capacity]={};
 SPH_HD void reverse(){for(int n=this->count-1;n>=0;--n){const auto x=this->nodes[n];if(quotient[n]){if(x.a>=0)this->nodes[x.a].bar+=x.bar/x.da;if(x.b>=0)this->nodes[x.b].bar-=x.bar*x.db/x.da;}else{if(x.a>=0)this->nodes[x.a].bar+=x.da*x.bar;if(x.b>=0)this->nodes[x.b].bar+=x.db*x.bar;}}}
};
template<class T,bool Reverse,int Capacity>struct Scalar:pair_ad::Number<T,Reverse,Capacity>{
 using Base=pair_ad::Number<T,Reverse,Capacity>;using Base::Base;
 SPH_HD Scalar()=default;
 SPH_HD Scalar(Base x):Base(x){}
 SPH_HD static Scalar leaf(T value,T tangent,QuotientTrace<T,Capacity>* trace,int slot,int64_t at,bool active){return Base::leaf(value,tangent,trace,slot,at,active);}
 SPH_HD Scalar& operator+=(Scalar b){return *this=*this+b;}
 SPH_HD Scalar& operator-=(Scalar b){return *this=*this-b;}
 SPH_HD Scalar& operator*=(Scalar b){return *this=*this*b;}
};
#define PESPH_SCALAR_OP(OP) template<class T,bool R,int N>SPH_HD Scalar<T,R,N> operator OP(Scalar<T,R,N> a,Scalar<T,R,N> b){using B=pair_ad::Number<T,R,N>;return pair_ad::operator OP(static_cast<B>(a),static_cast<B>(b));}
PESPH_SCALAR_OP(+) PESPH_SCALAR_OP(-) PESPH_SCALAR_OP(*)
#undef PESPH_SCALAR_OP
template<class T,bool R,int N>SPH_HD Scalar<T,R,N> operator-(Scalar<T,R,N> a){return pair_ad::operator-(static_cast<pair_ad::Number<T,R,N>>(a));}
template<class T,bool R,int N>SPH_HD Scalar<T,R,N> operator/(Scalar<T,R,N> a,Scalar<T,R,N> b){
 using S=Scalar<T,R,N>;using B=typename S::Base;const T value=a.v/b.v;
 if constexpr(R){S c=B::binary(value,a,b,T(0),T(0));if(c.node>=0){auto trace=static_cast<QuotientTrace<T,N>*>(c.trace);trace->quotient[c.node]=1;trace->nodes[c.node].da=b.v;trace->nodes[c.node].db=value;}return c;}
 else{S c(value);if(a.node>=0||b.node>=0)c.node=0;if(a.node>=0)c.d+=a.d/b.v;if(b.node>=0)c.d-=b.d*value/b.v;return c;}
}
#define PESPH_SCALAR_COMPARE(OP) template<class T,bool R,int N>SPH_HD bool operator OP(Scalar<T,R,N> a,Scalar<T,R,N> b){return a.v OP b.v;}
PESPH_SCALAR_COMPARE(<) PESPH_SCALAR_COMPARE(>) PESPH_SCALAR_COMPARE(<=) PESPH_SCALAR_COMPARE(>=) PESPH_SCALAR_COMPARE(==) PESPH_SCALAR_COMPARE(!=)
#undef PESPH_SCALAR_COMPARE
template<class T,bool R,int N>SPH_HD Scalar<T,R,N> pow(Scalar<T,R,N>a,Scalar<T,R,N>b){using B=pair_ad::Number<T,R,N>;return pair_ad::pow(static_cast<B>(a),static_cast<B>(b));}
template<class T,bool R,int N>SPH_HD Scalar<T,R,N> exp(Scalar<T,R,N>a){return pair_ad::exp(static_cast<pair_ad::Number<T,R,N>>(a));}
template<class T,bool R,int N,int K>SPH_HD Scalar<T,R,N> primitive(T value,const Scalar<T,R,N>(&x)[K],const T(&partial)[K]){using S=Scalar<T,R,N>;using B=typename S::Base;S result(value);for(int k=0;k<K;++k)if(x[k].node>=0)result=B::binary(value,result,x[k],T(1),partial[k]);return result;}
template<class T,bool R,int N>SPH_HD Scalar<T,R,N> maximum_support(Scalar<T,R,N> a,Scalar<T,R,N> b){
 using B=pair_ad::Number<T,R,N>;return pair_ad::maximum_support(static_cast<B>(a),static_cast<B>(b));
}
}
