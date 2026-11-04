#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "util/directionality.h"
namespace sph_native::frontend::incompressible {
enum Field{MASS,RRHO,VOLUME,A,B,GA,GB,L,QAREA,RAREA,FIELDS};
struct Buffers{Tensors fields;Tensor output;double normalization;int mode;};
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T* output;T normalization;
 struct Query{int64_t index;crk::Coefficients<T,D,Mode==0> correction;};
 SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
 SPH_HD Query prepare(int64_t i)const{return {i,crk::prepare<T,D,Mode==0>({f[A],f[B],f[GA],f[GB]},i)};}
 SPH_HD neighborhood::Sums<T,D+1> identity(const Query&)const{return {};}
 SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,D+1>& sum)const{
  const auto i=q.index;T dx[D],w,radial;const T r=warp_compat::displacement(a,i,j,dx);pair_kernel(a,i,j,r,w,radial);w*=normalization;
  if constexpr(Mode==0){
   radial*=normalization*warp_compat::gradient_scale(r);T gradient[D],raw[D];crk::gradient(q.correction,dx,w,radial,raw);
   if(f[L])for(int d=0;d<D;++d){gradient[d]=T(0);for(int c=0;c<D;++c)gradient[d]+=f[L][i*D*D+d*D+c]*raw[c];}else for(int d=0;d<D;++d)gradient[d]=raw[d];
   const T volume=f[RAREA][j];T norm=T(0);for(int d=0;d<D;++d){sum.values[d]+=volume*gradient[d];norm+=gradient[d]*gradient[d];}
   if(a.rkind[j]==0)sum.values[D]+=volume*volume/a.mass[j]*norm;
  }else{
   const T volume=f[VOLUME]?f[VOLUME][j]:a.mass[j]/f[RRHO][j],value=crk::value(q.correction,dx,w);
   for(int d=0;d<D;++d)sum.values[d]+=volume*f[RRHO][j]*value*dx[d];
  }
 }
 SPH_HD void finish(const Query& q,const neighborhood::Sums<T,D+1>& sum)const{
  if constexpr(Mode==0){T norm=T(0);for(int d=0;d<D;++d)norm+=sum.values[d]*sum.values[d];output[q.index]=f[QAREA][q.index]/f[MASS][q.index]*norm+f[QAREA][q.index]*sum.values[D];}
  else for(int d=0;d<D;++d)output[q.index*D+d]=sum.values[d];
 }
};
template<class T,int D>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;
 template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D,Mode> op{};op.a=a;op.normalization=T(b.normalization);op.output=b.output.mutable_data_ptr<T>();for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);Executor{}(n,op,Loader<T,D>{a},a,launch);}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{if(b.mode==0)typed<T,D,0>(n,a,launch);else typed<T,D,1>(n,a,launch);}
};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
