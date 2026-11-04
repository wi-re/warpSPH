#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "modules/dissipation/native/csrc_rates/nt_rates.h"
#include "util/directionality.h"
#include <limits>
namespace sph_native::frontend::util {
enum Field{A,B,VALUES,JACOBIAN,BALSARA,FIELDS};
struct Buffers{Tensors fields,outputs;std::vector<double> params;int mode,components,policy,limiter;int64_t row_start;};
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T *value,*count;int32_t* integers;T normalization,crit,fold,balsara_power;int components,policy,limiter;int64_t row_start;
 struct Query{int64_t index;crk::Coefficients<T,D,false> correction;};
 struct Accumulator{T values[9]{};T nearest=std::numeric_limits<T>::infinity(),count=T(0);int64_t integers=0;template<class R>SPH_HD void reduce(const R&)const{}};
 SPH_HD bool allowed(int64_t i)const{if constexpr(Mode==2)return a.qkind[i]==0;if constexpr(Mode==3)return true;return query_allowed(a.qkind[i],a.direction);}
 SPH_HD Query prepare(int64_t i)const{return {i,crk::prepare<T,D,false>({f[A],f[B],nullptr,nullptr},i)};}
 SPH_HD Accumulator identity(const Query&)const{return {};}
 SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,Accumulator& sum)const{
  const auto i=q.index;T dx[D];const T radius=warp_compat::displacement(a,i,j,dx);
  if constexpr(Mode==2){if(i+row_start==j||a.rkind[j]!=0)return;sum.nearest=radius<sum.nearest?radius:sum.nearest;sum.count+=T(1);}
  else if constexpr(Mode==3){if(i+row_start==j)return;T phi=T(1);if(policy!=1)phi=dissipation::pair_phi<T,D>(f[JACOBIAN]+(i+row_start)*D*D,f[JACOBIAN]+j*D*D,dx,a.qh[i],a.rh[j],crit,fold,limiter);if(policy==3){const T b=T(.5)*(f[BALSARA][i+row_start]+f[BALSARA][j]);if(b>T(0))phi*=T(1)-std::pow(b,balsara_power);}sum.values[0]+=phi;sum.count+=T(1);}
  else{T w,g;pair_kernel(a,i,j,radius,w,g);if(crk::value(q.correction,dx,w*normalization)>T(0)){if constexpr(Mode==0)++sum.integers;else for(int k=0;k<components;++k)sum.values[k]+=f[VALUES][j*components+k];}}
 }
 SPH_HD void finish(const Query& q,const Accumulator& sum)const{const auto i=q.index;if constexpr(Mode==0)integers[i]=int32_t(sum.integers);else if constexpr(Mode==1)for(int k=0;k<components;++k)value[i*components+k]=sum.values[k];else if constexpr(Mode==2){value[i]=sum.nearest;count[i]=sum.count;}else value[i]=sum.values[0]/(sum.count>T(1)?sum.count:T(1));}
};
template<class T,int D,int Mode>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return Mode>=2||reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
struct Rows{const Buffers& b;template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D,Mode> op{};op.a=a;op.normalization=T(b.params[0]);op.crit=T(b.params[1]);op.fold=T(b.params[2]);op.balsara_power=T(b.params[3]);op.components=b.components;op.policy=b.policy;op.limiter=b.limiter;op.row_start=b.row_start;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);if constexpr(Mode==0)op.integers=b.outputs[0].mutable_data_ptr<int32_t>();else op.value=b.outputs[0].mutable_data_ptr<T>();if constexpr(Mode==2)op.count=b.outputs[1].mutable_data_ptr<T>();neighborhood::launch_serial_csr(n,op,Loader<T,D,Mode>{a},a,launch);}template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{switch(b.mode){case 0:typed<T,D,0>(n,a,launch);break;case 1:typed<T,D,1>(n,a,launch);break;case 2:typed<T,D,2>(n,a,launch);break;case 3:typed<T,D,3>(n,a,launch);break;}}};
}
