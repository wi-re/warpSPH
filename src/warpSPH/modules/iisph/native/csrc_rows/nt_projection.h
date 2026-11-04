#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
namespace sph_native::frontend::projection {
enum Field{VOLUME,DENSITY,GRADIENT,WALL,CONTACT_PRESSURE,PRESSURE,CONTACT,DENOMINATOR,VALUE,GRAVITY,FIELDS};
struct Buffers{Tensors fields;Tensor output;double normalization;int mode;int64_t row_start;};
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T* output;T normalization;int64_t row_start;
 using Accumulator=neighborhood::Sums<T,D>;
 SPH_HD bool allowed(int64_t i)const{return Mode==0||Mode==1||a.qkind[i]==0;}
 SPH_HD int64_t prepare(int64_t i)const{return i;}
 SPH_HD Accumulator identity(int64_t)const{return {};}
 SPH_HD T point_weight(const T* x,const T* y,T h)const{T dx[D],w,radial;const T r=warp_compat::minimum_image_displacement<T,D>(x,y,a.lo,a.hi,a.periodic,dx);kernel_pair_value<T,D>(r,h,a.kernel,w,radial);return normalization*w;}
 SPH_HD void interact(int64_t i,int64_t j,neighborhood::Neighbor,Accumulator& sum)const{
  T dx[D],w,radial;const T r=warp_compat::displacement(a,i,j,dx);pair_kernel(a,i,j,r,w,radial);radial*=normalization*warp_compat::gradient_scale(r);
  T g[D];for(int d=0;d<D;++d)g[d]=radial*dx[d];const T volume=f[VOLUME][j];const auto global=i+row_start;
  if constexpr(Mode==0||Mode==1)for(int d=0;d<D;++d)sum.values[d]+=volume*g[d];
  else if constexpr(Mode==2){T dot=T(0);for(int d=0;d<D;++d)dot+=(f[VALUE][global*D+d]-f[VALUE][j*D+d])*g[d];sum.values[0]+=volume*dot;}
  else if constexpr(Mode==3)for(int d=0;d<D;++d)sum.values[d]-=volume*f[PRESSURE][j]/(f[DENSITY][j]*f[DENSITY][j])*g[d];
  else if constexpr(Mode==4){T dot=T(0);for(int d=0;d<D;++d)dot+=g[d]*g[d];sum.values[0]+=volume*dot;}
  else if constexpr(Mode==5){if(f[DENOMINATOR][j]>T(0)){
   const T weight=point_weight(a.qx+i*D,f[CONTACT]+j*D,a.rh[j]);const T interpolation=f[VOLUME][global]*weight/f[DENOMINATOR][j];
   T dot=T(0);for(int d=0;d<D;++d)dot+=g[d]*f[WALL][j*D+d];sum.values[0]+=volume*interpolation*dot;
  }}else{T offset[D];warp_compat::minimum_image_displacement<T,D>(a.rx+j*D,f[CONTACT]+global*D,a.lo,a.hi,a.periodic,offset);T dot=T(0);for(int d=0;d<D;++d)dot+=f[GRAVITY][global*D+d]*offset[d];for(int d=0;d<D;++d)sum.values[d]-=volume*dot*g[d];}
 }
 SPH_HD void finish(int64_t i,const Accumulator& sum)const{
  constexpr bool vector=Mode==0||Mode==1||Mode==3||Mode==6;const auto global=i+row_start;
  if constexpr(Mode>=2)if(a.qkind[i]!=0){if constexpr(vector)for(int d=0;d<D;++d)output[i*D+d]=T(0);else output[i]=T(0);return;}
  if constexpr(Mode==0)for(int d=0;d<D;++d)output[i*D+d]=sum.values[d]+f[WALL][global*D+d];
  else if constexpr(Mode==1||Mode==6)for(int d=0;d<D;++d)output[i*D+d]=sum.values[d];
  else if constexpr(Mode==2){T dot=T(0);for(int d=0;d<D;++d)dot+=f[VALUE][global*D+d]*f[WALL][global*D+d];output[i]=sum.values[0]+dot;}
  else if constexpr(Mode==3)for(int d=0;d<D;++d)output[i*D+d]=(-f[GRADIENT][global*D+d]*f[PRESSURE][global]/(f[DENSITY][global]*f[DENSITY][global])-f[WALL][global*D+d]*f[CONTACT_PRESSURE][global])+sum.values[d];
  else if constexpr(Mode==4){T dot=T(0);for(int d=0;d<D;++d)dot+=f[GRADIENT][global*D+d]*f[GRADIENT][global*D+d];output[i]=-(dot+f[VOLUME][global]*sum.values[0])/(f[DENSITY][global]*f[DENSITY][global]);}
  else{T value=sum.values[0];if(f[DENOMINATOR][global]>T(0)){
   const T weight=point_weight(a.qx+i*D,f[CONTACT]+global*D,a.qh[i]);const T interpolation=f[VOLUME][global]*weight/f[DENOMINATOR][global];
   T dot=T(0);for(int d=0;d<D;++d)dot+=f[GRADIENT][global*D+d]*f[WALL][global*D+d];value-=interpolation*dot;
  }output[i]=value;}
 }
};
template<class T,int D,int Mode>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return a.rkind[j]==((Mode==1||Mode==6)?1:0);}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;
 template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D,Mode> op{};op.a=a;op.normalization=T(b.normalization);op.row_start=b.row_start;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);op.output=b.output.mutable_data_ptr<T>();Executor{}(n,op,Loader<T,D,Mode>{a},a,launch);}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{switch(b.mode){case 0:typed<T,D,0>(n,a,launch);break;case 1:typed<T,D,1>(n,a,launch);break;case 2:typed<T,D,2>(n,a,launch);break;case 3:typed<T,D,3>(n,a,launch);break;case 4:typed<T,D,4>(n,a,launch);break;case 5:typed<T,D,5>(n,a,launch);break;case 6:typed<T,D,6>(n,a,launch);break;}}
};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
