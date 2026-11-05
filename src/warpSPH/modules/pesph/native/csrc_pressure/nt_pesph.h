#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "modules/adaptiveSupport/native/csrc_moments/nt_support.h"
namespace sph_native::frontend::pesph {
enum Field{MASS,QVEL,RVEL,QWEIGHT,RWEIGHT,QFACTOR,RFACTOR,QGRADH,RGRADH,FIELDS};
struct Buffers{Tensors fields,outputs;double normalization;int mode;int64_t row_start;};
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T* out[5];T normalization;int64_t row_start;
 SPH_HD bool allowed(int64_t)const{return true;}
 SPH_HD int64_t prepare(int64_t i)const{return i;}
 SPH_HD neighborhood::Sums<T,5> identity(int64_t)const{return {};}
 SPH_HD void interact(int64_t i,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,5>& sum)const{
  if constexpr(Mode==1)if(i+row_start==j)return;
  T dx[D],wi,gi;const T r=warp_compat::displacement(a,i,j,dx);kernel_pair_value<T,D>(r,a.qh[i],a.kernel,wi,gi);wi*=normalization;
  if constexpr(Mode==0){support::Operator<T,D> shape{};shape.a=a;shape.normalization=normalization;const T derivative=shape.derivative(r,a.qh[i]);sum.values[0]+=wi;sum.values[1]+=f[RWEIGHT][j]*wi;sum.values[2]+=derivative;sum.values[3]+=f[RWEIGHT][j]*derivative;sum.values[4]+=a.mass[j]*wi;}
  else{T wj,gj;kernel_pair_value<T,D>(r,a.rh[j],a.kernel,wj,gj);const T scale=normalization*warp_compat::gradient_scale(r);gi*=scale;gj*=scale;
   const T left=(f[QWEIGHT][i]*f[QFACTOR][i]/f[MASS][i])*(f[RWEIGHT][j]-f[QGRADH][i]);
   const T right=(f[RWEIGHT][j]*f[RFACTOR][j]/f[MASS][i])*(f[QWEIGHT][i]-f[RGRADH][j]);
   T dot=T(0);for(int d=0;d<D;++d){const T gradient_i=gi*dx[d],gradient_j=gj*dx[d];sum.values[d]-=left*gradient_i+right*gradient_j;dot+=(f[QVEL][i*D+d]-f[RVEL][j*D+d])*gradient_i;}sum.values[D]+=left*dot;
  }
 }
 SPH_HD void finish(int64_t i,const neighborhood::Sums<T,5>& sum)const{if constexpr(Mode==0)for(int k=0;k<5;++k)out[k][i]=sum.values[k];else{for(int d=0;d<D;++d)out[0][i*D+d]=sum.values[d];out[1][i]=sum.values[D];}}
};
struct Loader{SPH_HD bool allowed(int64_t)const{return true;}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D,Mode> op{};op.a=a;op.normalization=T(b.normalization);op.row_start=b.row_start;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);for(size_t k=0;k<b.outputs.size();++k)op.out[k]=b.outputs[k].mutable_data_ptr<T>();Executor{}(n,op,Loader{},a,launch);}template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{if(b.mode==0)typed<T,D,0>(n,a,launch);else typed<T,D,1>(n,a,launch);}};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
