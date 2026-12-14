#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "util/directionality.h"
#include <cmath>
namespace sph_native::frontend::ac {
enum Field{QRHO,RRHO,QP,RP,VOLUME,VELOCITY,VISCOSITY_VELOCITY,FLUID_DIV,MASK,FIELDS};
struct Buffers{Tensors fields,outputs;double normalization,nu;int mode,pressure;bool acoustic;int64_t row_start;};
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];const int32_t* masks;T* out[4];T normalization,nu;int pressure;bool acoustic,mask_field;int64_t row_start;
 SPH_HD bool allowed(int64_t i)const{if constexpr(Mode==0)return query_allowed(a.qkind[i],a.direction);else return true;}
 SPH_HD int64_t prepare(int64_t i)const{return i;}
 SPH_HD neighborhood::Sums<T,3*D+1> identity(int64_t)const{return {};}
 SPH_HD void interact(int64_t i,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,3*D+1>& sum)const{
  T dx[D],w,g;const T radius=warp_compat::displacement(a,i,j,dx);pair_kernel(a,i,j,radius,w,g);w*=normalization;g*=normalization*warp_compat::gradient_scale(radius);
  const T rhoi=f[QRHO][i],rhoj=f[RRHO][j],volume=f[VOLUME]?f[VOLUME][j]:a.mass[j]/rhoj;
  if constexpr(Mode==0){const T pi=f[QP][i],pj=f[RP][j],den=std::abs(pi+pj);sum.values[0]+=(std::abs(pi-pj)/(den>T(1e-8)?den:T(1e-8)))*w*volume;sum.values[1]+=w*volume;}
  else{const auto qi=i+row_start;const T pi=f[QP][qi],pj=f[RP][j];T pairP=pi+pj;
   if(pressure==0)pairP=pj-pi;else if(pressure==2){const int32_t mask=mask_field?masks[qi]:0;if(pi<T(0)&&mask!=1)pairP=pj-pi;}else if(pressure==3)pairP=pi;else if(pressure==4)pairP=pj;else if(pressure==5)pairP=(pj/(rhoj*rhoj)+pi/(rhoi*rhoi))*(rhoi*rhoj);
   T ux=T(0),r2=T(0),div=T(0);for(int d=0;d<D;++d){ux+=(f[VELOCITY][qi*D+d]-f[VISCOSITY_VELOCITY][j*D+d])*dx[d];r2+=dx[d]*dx[d];div+=((f[VELOCITY][j*D+d]-f[VELOCITY][qi*D+d])*volume)*(g*dx[d]);}sum.values[0]+=div;
   const T mu=ux/(r2+T(1e-14)*a.qh[i]*a.qh[i]),factor=T(2*(D+2))*nu;
   for(int d=0;d<D;++d){const T grad=g*dx[d];sum.values[1+d]+=volume*pairP*grad;sum.values[D+1+d]+=volume*mu*factor*grad/((rhoj+rhoi)/T(2));if(acoustic&&a.qkind[i]==0&&a.rkind[j]==0)sum.values[2*D+1+d]+=(f[FLUID_DIV][qi]+f[FLUID_DIV][j])*volume*grad;}
  }
 }
 SPH_HD void finish(int64_t i,const neighborhood::Sums<T,3*D+1>& sum)const{if constexpr(Mode==0){out[0][i]=sum.values[0];out[1][i]=sum.values[1];}else{out[0][i]=sum.values[0];for(int d=0;d<D;++d){out[1][i*D+d]=-sum.values[1+d]/f[QRHO][i];out[2][i*D+d]=sum.values[D+1+d];out[3][i*D+d]=sum.values[2*D+1+d];}}}
};
template<class T,int D,int Mode>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{if constexpr(Mode==0)return reference_allowed(a.rkind[j],a.direction);else return a.rkind[j]!=2;}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D,Mode> op{};op.a=a;op.normalization=T(b.normalization);op.nu=T(b.nu);op.pressure=b.pressure;op.acoustic=b.acoustic;op.row_start=b.row_start;for(int k=0;k<FIELDS;++k)if(k!=MASK)op.f[k]=ptr<T>(b.fields[k]);op.masks=ptr<int32_t>(b.fields[MASK]);op.mask_field=b.fields[MASK].defined()&&b.fields[MASK].numel()>1;for(size_t k=0;k<b.outputs.size();++k)op.out[k]=b.outputs[k].mutable_data_ptr<T>();Executor{}(n,op,Loader<T,D,Mode>{a},a,launch);}template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{if(b.mode==0)typed<T,D,0>(n,a,launch);else typed<T,D,1>(n,a,launch);}};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
