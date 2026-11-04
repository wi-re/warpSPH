#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "util/directionality.h"
#include <cmath>
namespace sph_native::frontend::liu {
enum Field{QRHO,RRHO,QMAS,VOLUME,A,B,GA,GB,L,VALUE,QVEL,RVEL,OFFSET,FIELDS};
struct Buffers{Tensors fields,outputs;double normalization;};
template<class T,int D>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T* out[3];int32_t* counts;T normalization;
 struct Query{int64_t index;crk::Coefficients<T,D,true> correction;};
 struct Accumulator{T values[(D+1)*(D+2)]{};int32_t count=0;template<class R>SPH_HD void reduce(const R& r){for(auto& x:values)r.sum(x);r.sum(count);}};
 SPH_HD bool allowed(int64_t i)const{return true;}
 SPH_HD Query prepare(int64_t i)const{return {i,crk::prepare<T,D,true>({f[A],f[B],f[GA],f[GB]},i)};}
 SPH_HD Accumulator identity(const Query&)const{return {};}
 SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,Accumulator& sum)const{
  const auto i=q.index;T dx[D],w,g,raw[D],gradient[D];const T radius=warp_compat::displacement(a,i,j,dx);
  kernel_pair_value<T,D>(radius,a.rh[j],a.kernel,w,g);
  w*=normalization;g*=normalization*warp_compat::gradient_scale(radius);crk::gradient(q.correction,dx,w,g,raw);
  if(f[L])for(int d=0;d<D;++d){gradient[d]=T(0);for(int e=0;e<D;++e)gradient[d]+=f[L][i*D*D+d*D+e]*raw[e];}else for(int d=0;d<D;++d)gradient[d]=raw[d];
  w=crk::value(q.correction,dx,w);
  const T volume=f[VOLUME]?f[VOLUME][j]:a.mass[j]/f[RRHO][j],value=f[VALUE][j];
  sum.values[0]+=volume*value*w;for(int d=0;d<D;++d)sum.values[d+1]+=volume*value*gradient[d];
  constexpr int M=D+1,O=D+1;sum.values[O]+=volume*w;
  for(int d=0;d<D;++d){sum.values[O+(d+1)*M]+=volume*gradient[d];sum.values[O+d+1]+=-volume*dx[d]*w;for(int e=0;e<D;++e)sum.values[O+(d+1)*M+e+1]+=-volume*(dx[d]*gradient[e]);}
  if(radius<a.rh[j])++sum.count;
 }
 SPH_HD void finish(const Query& q,const Accumulator& sum)const{const auto i=q.index;out[0][i]=sum.values[D+1];for(int d=0;d<D+1;++d)out[1][i*(D+1)+d]=sum.values[d];for(int k=0;k<(D+1)*(D+1);++k)out[2][i*(D+1)*(D+1)+k]=sum.values[D+1+k];counts[i]=sum.count;}
};
template<class T,int D>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D> op{};op.a=a;op.normalization=T(b.normalization);for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);for(size_t k=0;k+1<b.outputs.size();++k)op.out[k]=b.outputs[k].mutable_data_ptr<T>();op.counts=b.outputs.back().mutable_data_ptr<int32_t>();Executor{}(n,op,Loader<T,D>{a},a,launch);}};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
