#pragma once
#include "config.h"
#include <cmath>
#include <cstdint>
#include <limits>
namespace sph_native::frontend::godunov {
// Certify that wider local differentiation follows the literal FP32 branches.
// Every scalar comparison is recorded, including nested limiter/Riemann choices.
// Exceptional intermediate arithmetic keeps the original replay.
struct InutsukaBranches {
 uint64_t bits[8]={};int count=0;bool finite=true;
 SPH_HD void decision(bool b){if(count>=512){finite=false;return;}if(b)bits[count/64]|=uint64_t(1)<<(count%64);++count;}
 SPH_HD bool same(const InutsukaBranches& b)const{if(!finite||!b.finite||count!=b.count)return false;for(int k=0;k<8;++k)if(bits[k]!=b.bits[k])return false;return true;}
};
template<class T>struct InutsukaChecked {
 T v;InutsukaBranches* branches=nullptr;
 SPH_HD InutsukaChecked(T x=0):v(x){}
 SPH_HD InutsukaChecked(T x,InutsukaBranches* b):v(x),branches(b){if(b&&!std::isfinite(x))b->finite=false;}
 SPH_HD InutsukaChecked& operator+=(InutsukaChecked b){return *this=*this+b;}
 SPH_HD InutsukaChecked& operator-=(InutsukaChecked b){return *this=*this-b;}
 SPH_HD InutsukaChecked& operator*=(InutsukaChecked b){return *this=*this*b;}
};
#define INUTSUKA_ARITH(OP) template<class T>SPH_HD InutsukaChecked<T> operator OP(InutsukaChecked<T>a,InutsukaChecked<T>b){return {a.v OP b.v,a.branches?a.branches:b.branches};}
INUTSUKA_ARITH(+) INUTSUKA_ARITH(-) INUTSUKA_ARITH(*) INUTSUKA_ARITH(/)
#undef INUTSUKA_ARITH
template<class T>SPH_HD InutsukaChecked<T> operator-(InutsukaChecked<T>a){return {-a.v,a.branches};}
#define INUTSUKA_CMP(OP) template<class T>SPH_HD bool operator OP(InutsukaChecked<T>a,InutsukaChecked<T>b){bool r=a.v OP b.v;auto p=a.branches?a.branches:b.branches;if(p)p->decision(r);return r;}
INUTSUKA_CMP(<) INUTSUKA_CMP(>) INUTSUKA_CMP(<=) INUTSUKA_CMP(>=) INUTSUKA_CMP(==) INUTSUKA_CMP(!=)
#undef INUTSUKA_CMP
template<class T>SPH_HD InutsukaChecked<T> sqrt(InutsukaChecked<T>a){return {std::sqrt(a.v),a.branches};}
template<class T>SPH_HD InutsukaChecked<T> exp(InutsukaChecked<T>a){return {std::exp(a.v),a.branches};}
template<class T>SPH_HD InutsukaChecked<T> abs(InutsukaChecked<T>a){if(a.branches)a.branches->decision(a.v<T(0));return {std::abs(a.v),a.branches};}
template<class T>SPH_HD InutsukaChecked<T> pow(InutsukaChecked<T>a,InutsukaChecked<T>b){return {std::pow(a.v,b.v),a.branches?a.branches:b.branches};}
}
