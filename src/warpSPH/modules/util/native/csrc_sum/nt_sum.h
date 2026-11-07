#pragma once
#include "execution/dispatch.h"
#include "math/queryGeometry.h"
#include "polyfit/native/csrc_polyfit/nt_polyfit_kernel.h"
#include "util/directionality.h"
#include <torch/headeronly/util/Half.h>
#include <type_traits>
namespace sph_native::frontend::sum {
struct Buffers {Tensor A,B,values,mask,output;Tensors transpose;double scale;bool reverse;};
template<class T,int D>struct Mask {
 RowArgs<T,D> a;const T *A,*B;T scale;bool* mask;bool reverse;IndexView offsets,queries;const int32_t* counts;
 SPH_HD bool admitted(int64_t i,int64_t j)const{
  if(!query_allowed(a.qkind[i],a.direction)||!reference_allowed(a.rkind[j],a.direction))return false;
  T x[D];const T r=QueryGeometry<T,D>(a.qx+i*D,a.lo,a.hi,a.periodic).distance(a.rx+j*D,x);
  auto one=[&](T h){return polyfit::LiteralKernel<T,D>{x,r,h,a.kernel}.value();};
  T w;if(a.support==14||a.support==15)w=(one(a.qh[i])+one(a.rh[j]))/T(2);
  else w=one(a.support==11?a.qh[i]:a.support==12?a.rh[j]:a.support==13?(a.qh[i]+a.rh[j])/T(2):a.qh[i]>a.rh[j]?a.qh[i]:a.rh[j]);
  w*=scale;if(A){T p=0;for(int c=0;c<D;++c)p+=B[i*D+c]*x[c];w=A[i]*(T(1)+p)*w;}
  return w>T(0);
 }
 SPH_HD void operator()(int64_t owner)const{
  const int64_t begin=reverse?offsets[owner]:a.offsets[owner];const int count=reverse?counts[owner]:a.counts[owner];
  for(int k=0;k<count;++k){const auto at=begin+k;mask[at]=reverse?admitted(queries[at],owner):admitted(owner,a.neighbors[at]);}
 }
};
struct Masks {const Buffers& b;template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{
 Mask<T,D> task{a,ptr<T>(b.A),ptr<T>(b.B),T(b.scale),b.mask.mutable_data_ptr<bool>(),b.reverse,{},{},nullptr};
 if(b.reverse){task.offsets=index_view(b.transpose[0]);task.counts=b.transpose[1].const_data_ptr<int32_t>();task.queries=index_view(b.transpose[2]);}
 launch(b.reverse?a.references:n,task);
}};
template<class F>SPH_HD F add(F a,F b){
 if constexpr(std::is_integral_v<F>&&!std::is_same_v<F,bool>){using U=std::make_unsigned_t<F>;return F(U(a)+U(b));}
 else return F(a+b);
}
template<class F>struct Reduction {
 IndexView offsets,ids;const int32_t* counts;const bool* mask;const F* values;F* output;int64_t components;
 SPH_HD void operator()(int64_t thread)const{
  const auto row=thread/components,c=thread%components;F sum=F(0);
  for(int k=0;k<counts[row];++k){const auto at=offsets[row]+k;if(mask[at])sum=add(sum,values[ids[at]*components+c]);}
  output[thread]=sum;
 }
};
template<class F,class Launch>void reduce(const Tensors& t,const Buffers& b,const Launch& launch){
 const auto& shape=b.output.sizes();int64_t components=1;for(size_t d=1;d<shape.size();++d)components*=shape[d];
 const auto& v=b.reverse?b.transpose:t;const auto offsets=b.reverse?v[0]:t[OFFSETS],counts=b.reverse?v[1]:t[COUNTS],ids=b.reverse?v[2]:t[NEIGHBORS];
 launch(shape[0]*components,Reduction<F>{index_view(offsets),index_view(ids),counts.const_data_ptr<int32_t>(),b.mask.const_data_ptr<bool>(),b.values.const_data_ptr<F>(),b.output.mutable_data_ptr<F>(),components});
}
template<class Launch>void field_dispatch(const Tensors&t,const Buffers&b,const Launch&launch){
 switch(b.values.scalar_type()){
 case ScalarType::Half:reduce<c10::Half>(t,b,launch);break;
 case ScalarType::Float:reduce<float>(t,b,launch);break;
 case ScalarType::Double:reduce<double>(t,b,launch);break;
 case ScalarType::Char:reduce<int8_t>(t,b,launch);break;
 case ScalarType::Short:reduce<int16_t>(t,b,launch);break;
 case ScalarType::Int:reduce<int32_t>(t,b,launch);break;
 case ScalarType::Long:reduce<int64_t>(t,b,launch);break;
 case ScalarType::Byte:reduce<uint8_t>(t,b,launch);break;
 case ScalarType::Bool:reduce<bool>(t,b,launch);break;
 default:break;
 }
}
// The reference tapes the zero-seeded kernel path behind its discrete gate.
// At singular inputs that replay can be NaN; reproduce it separately from the
// field transpose, whose admitted-edge derivative remains well defined.
struct ZeroBuffers {Tensor A,B;Tensors transpose,bars;double scale;bool reference;};
template<class T,int D>struct ZeroRows {
 RowArgs<T,D> a;const T *A,*B;T scale;IndexView offsets,queries;const int32_t* counts;T* bars[7];bool reference;
 SPH_HD void operator()(int64_t owner)const{
  const int count=reference?counts[owner]:a.counts[owner];const auto begin=reference?offsets[owner]:a.offsets[owner];
  for(int k=0;k<count;++k){const auto i=reference?queries[begin+k]:owner,j=reference?owner:a.neighbors[begin+k];
   if(!query_allowed(a.qkind[i],a.direction)||!reference_allowed(a.rkind[j],a.direction))continue;
   T x[D],bx[D]={},bhi=0,bhj=0,bA=0,bB[D]={};const T r=QueryGeometry<T,D>(a.qx+i*D,a.lo,a.hi,a.periodic).distance(a.rx+j*D,x);
   auto value=[&](T h){return polyfit::LiteralKernel<T,D>{x,r,h,a.kernel}.value();};
   const T hi=a.qh[i],hj=a.rh[j];T w;
   if(a.support==14||a.support==15)w=(value(hi)+value(hj))/T(2);
   else w=value(a.support==11?hi:a.support==12?hj:a.support==13?(hi+hj)/T(2):hi>hj?hi:hj);
   T bw=0;if(A){T p=0;for(int c=0;c<D;++c)p+=B[i*D+c]*x[c];p+=T(1);
    const T bproduct=(w*scale)*T(0),bp=A[i]*bproduct;bA=p*bproduct;bw=(A[i]*p)*T(0);
    for(int c=0;c<D;++c){bB[c]=x[c]*bp;bx[c]+=B[i*D+c]*bp;}}
   bw*=scale;
   auto one=[&](T h,T seed,T& bh){if(h==T(0)){bh+=T(NAN);for(int c=0;c<D;++c)bx[c]+=T(NAN);}
    else polyfit::LiteralKernel<T,D>{x,r,h,a.kernel}.value_reverse(seed,bx,bh);};
   if(a.support==14||a.support==15){one(hj,bw/T(2),bhj);one(hi,bw/T(2),bhi);}
   else if(a.support==11)one(hi,bw,bhi);else if(a.support==12)one(hj,bw,bhj);
   else if(a.support==13){T bh=0;one((hi+hj)/T(2),bw,bh);bhi=bhj=bh/T(2);}
   else if(hi>hj)one(hi,bw,bhi);else one(hj,bw,bhj);
   if(reference){bars[3][j]+=bhj;for(int c=0;c<D;++c)bars[1][j*D+c]-=bx[c];}
   else{bars[2][i]+=bhi;bars[5][i]+=bA;
    for(int c=0;c<D;++c){bars[0][i*D+c]+=bx[c];bars[6][i*D+c]+=bB[c];
     if(a.periodic[c]){const T wind=T(round((a.qx[i*D+c]-a.rx[j*D+c]-x[c])/(a.hi[c]-a.lo[c])));if(wind!=T(0))bars[4][i*D+c]-=wind*bx[c];}}}
  }
 }
};
struct Zeros {const ZeroBuffers& b;template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch&launch)const{
 ZeroRows<T,D> task{};task.a=a;task.A=ptr<T>(b.A);task.B=ptr<T>(b.B);task.scale=T(b.scale);task.reference=b.reference;
 for(int k=0;k<7;++k)task.bars[k]=b.bars[k].mutable_data_ptr<T>();
 task.offsets=index_view(b.transpose[0]);task.counts=b.transpose[1].const_data_ptr<int32_t>();task.queries=index_view(b.transpose[2]);
 launch(b.reference?a.references:n,task);
}};
void zero_gpu(const Tensors&,const ZeroBuffers&,int,int,int);
void run_gpu(const Tensors&,const Buffers&,int,int,int);
} // namespace sph_native::frontend::sum
