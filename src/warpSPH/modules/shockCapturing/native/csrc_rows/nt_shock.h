#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "util/directionality.h"
#include <cmath>
namespace sph_native::frontend::shock {
enum Field{QRHO,RRHO,VOLUME,A,B,GA,GB,L,QVEL,RVEL,QCS,RCS,QALPHA,RALPHA,QP,RP,QENT,RENT,RATIO,FIELDS};
struct Buffers{Tensors fields;Tensor output;double gamma,normalization,tiny;int mode;int64_t row_start;};
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T* output;T gamma,normalization,tiny;int64_t row_start;
 struct Query{int64_t index;crk::Coefficients<T,D,true> correction;};
 using Accumulator=neighborhood::Sums<T,D*D+2>;
 SPH_HD bool allowed(int64_t i)const{if constexpr(Mode==2||Mode==4)return true;else return query_allowed(a.qkind[i],a.direction);}
 SPH_HD Query prepare(int64_t i)const{return {i,crk::prepare<T,D,true>({f[A],f[B],f[GA],f[GB]},i)};}
 SPH_HD Accumulator identity(const Query&)const{return {};}
 SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,Accumulator& sum)const{
  const auto i=q.index;T dx[D],radius;
  if constexpr(Mode==4){
   T r2=T(0);for(int d=0;d<D;++d){T v=a.qx[i*D+d]-a.rx[j*D+d];if(a.periodic[d]){const T length=a.hi[d]-a.lo[d];v-=length*std::nearbyint(v/length);}dx[d]=v;r2+=v*v;}radius=std::sqrt(r2);
   const T z=radius/a.qh[i];if(z<T(1)){const T z2=z*z,weight=(T(1)-z2*z2)*a.mass[j];sum.values[0]+=weight*f[RATIO][j];sum.values[1]+=weight;}return;
  }else radius=warp_compat::displacement(a,i,j,dx);
  if constexpr(Mode==0){
   T w,radial,gradient[D],raw[D];pair_kernel(a,i,j,radius,w,radial);w*=normalization;radial*=normalization*warp_compat::gradient_scale(radius);crk::gradient(q.correction,dx,w,radial,raw);
   if(f[L])for(int d=0;d<D;++d){gradient[d]=T(0);for(int c=0;c<D;++c)gradient[d]+=f[L][i*D*D+d*D+c]*raw[c];}else for(int d=0;d<D;++d)gradient[d]=raw[d];
   const T volume=f[VOLUME]?f[VOLUME][j]:a.mass[j]/f[RRHO][j];
   for(int d=0;d<D;++d)for(int c=0;c<D;++c)sum.values[d*D+c]+=volume*(dx[d]*gradient[c]);
  }else{
   if constexpr(Mode==2)if(!query_allowed(a.qkind[i],a.direction))return;
   if(radius>=a.radius(i,j)&&i+row_start!=j)return;
   T ux=T(0);for(int d=0;d<D;++d)ux+=(f[QVEL][i*D+d]-f[RVEL][j*D+d])*dx[d];
   const T ci=f[QCS]?f[QCS][i]:T(1),cj=f[RCS]?f[RCS][j]:T(1);
   if constexpr(Mode==1){const T mu=ux/(radius+T(1e-14)*a.qh[i]);const T value=mu>T(0)?T(0):T(.5)*(ci+cj)-mu;if(value>sum.values[0])sum.values[0]=value;}
   else if constexpr(Mode==2){const T value=ci+cj-T(3)*ux/(radius+T(1e-14)*a.qh[i]);if(sum.values[1]==T(0)||value>sum.values[0]){sum.values[0]=value;sum.values[1]=T(1);}}
   else{
    if(i+row_start==j||radius>=a.radius(i,j)||radius<=T(0))return;
    const T signal=ci+cj-T(3)*(ux/radius);if(signal<=T(0))return;
    const T Pi=f[QP][i],Pj=f[RP][j],contrast=std::abs(Pi-Pj)/(Pi+Pj+T(1e-14));
    T w,radial;pair_kernel(a,i,j,radius,w,radial);radial*=normalization*warp_compat::gradient_scale(radius);
    T dot=T(0);for(int d=0;d<D;++d)dot+=(radial*dx[d])*dx[d];const T K=dot/radius;
    const T rhoi=f[QRHO][i],rhoj=f[RRHO][j],rho=T(.5)*(rhoi+rhoj),alpha=T(.5)*(f[QALPHA][i]+f[RALPHA][j]);
    const T ratio=std::pow(rhoj/(rhoi>T(1e-14)?rhoi:T(1e-14)),gamma-T(1));
    sum.values[0]+=(a.mass[j]/rho)*alpha*signal*contrast*(f[QENT][i]-f[RENT][j]*ratio)*K;
   }
  }
 }
 SPH_HD void finish(const Query& q,const Accumulator& sum)const{
  if constexpr(Mode==0)for(int c=0;c<D*D;++c)output[q.index*D*D+c]=sum.values[c];
  else if constexpr(Mode==2)output[q.index]=sum.values[1]!=T(0)?sum.values[0]:f[QCS][q.index];
  else if constexpr(Mode==4){T value=T(0);if(sum.values[1]>T(0))value=sum.values[0]/(sum.values[1]>tiny?sum.values[1]:tiny);output[q.index]=value<T(-1)?T(-1):(value>T(1)?T(1):value);}
  else output[q.index]=sum.values[0];
 }
};
template<class T,int D,int Mode>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return Mode==4||reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;
 template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{
  Operator<T,D,Mode> op{};op.a=a;op.gamma=T(b.gamma);op.normalization=T(b.normalization);op.tiny=T(b.tiny);op.row_start=b.row_start;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);op.output=b.output.mutable_data_ptr<T>();Executor{}.template run<Mode>(n,op,Loader<T,D,Mode>{a},a,launch);
 }
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{switch(b.mode){case 0:typed<T,D,0>(n,a,launch);break;case 1:typed<T,D,1>(n,a,launch);break;case 2:typed<T,D,2>(n,a,launch);break;case 3:typed<T,D,3>(n,a,launch);break;case 4:typed<T,D,4>(n,a,launch);break;}}
};
struct Serial{template<int Mode,class Op,class Load,class T,int D,class Launch>void run(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
