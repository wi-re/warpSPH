#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "util/directionality.h"
#include <cmath>
namespace sph_native::frontend::surface {
enum Field{A,B,AXIS,MASK,QNORMAL,RMASK,RNORMAL,FIELDS};
struct Buffers{Tensors fields,outputs;double normalization,threshold;int mode;int64_t row_start;};
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T *scalar,*vector;T normalization,threshold;int64_t row_start;
 struct Query{int64_t index;crk::Coefficients<T,D,false> correction;T cover[D]{};};
 struct Accumulator{T values[D+1]{};T best=T(1e30);int64_t winner=-1;template<class R>SPH_HD void reduce(const R&)const{}};
 SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
 SPH_HD T distance(int64_t i,int64_t j,T (&dx)[D])const{return warp_compat::displacement(a,i,j,dx);}
 SPH_HD T weight(const Query& q,int64_t j,T radius,const T (&dx)[D])const{T w,g;pair_kernel(a,q.index,j,radius,w,g);return crk::value(q.correction,dx,w*normalization);}
 SPH_HD Query prepare(int64_t i)const{
  Query q{i,crk::prepare<T,D,false>({f[A],f[B],nullptr,nullptr},i)};
  if constexpr(Mode==3){if(allowed(i)){const auto begin=a.offsets[i];for(int64_t local=0;local<a.counts[i];++local){const int64_t j=a.neighbors[begin+local];if(!reference_allowed(a.rkind[j],a.direction))continue;T dx[D];const T r=distance(i,j,dx);if(weight(q,j,r,dx)>T(0))for(int d=0;d<D;++d)q.cover[d]+=dx[d]/(r+T(1e-14)*a.qh[i]);}T length=T(0);for(int d=0;d<D;++d)length+=q.cover[d]*q.cover[d];length=std::sqrt(length);if(length>T(0))for(int d=0;d<D;++d)q.cover[d]/=length;}}
  return q;
 }
 SPH_HD Accumulator identity(const Query&)const{return {};}
 SPH_HD void interact(const Query& q,int64_t j,neighborhood::Neighbor,Accumulator& sum)const{
  const auto i=q.index;T dx[D];const T r=distance(i,j,dx);const bool self=i+row_start==j;
  if constexpr(Mode==0||Mode==1){
   if(self||r>a.radius(i,j))return;const T den=r>T(1e-30)?r:T(1e-30);
   if constexpr(Mode==0)for(int d=0;d<D;++d)sum.values[d]+=dx[d]/den;
   else{T cosine=T(0);for(int d=0;d<D;++d)cosine-=(dx[d]/den)*f[AXIS][i*D+d];cosine=cosine<T(-1)?T(-1):(cosine>T(1)?T(1):cosine);if(std::acos(cosine)<=threshold)sum.values[0]+=T(1);}
  }else if constexpr(Mode==2){if(weight(q,j,r,dx)>T(0))sum.values[0]+=f[MASK][j];}
  else if constexpr(Mode==3){
   if(weight(q,j,r,dx)<=T(0))return;T dot=T(0),length=T(0);for(int d=0;d<D;++d){dot-=(dx[d]/(r+T(1e-14)*a.qh[i]))*q.cover[d];length+=q.cover[d]*q.cover[d];}
   if((std::acos(dot)<=threshold/T(2)&&!self)||std::sqrt(length)<=T(.5))sum.values[0]+=T(1);
  }else if constexpr(Mode==4){
   const T h=a.rh[j],xi=packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel);if(r>=h)return;T target[D],tau[D]{},xjt[D];for(int d=0;d<D;++d)target[d]=a.qx[i*D+d]+f[QNORMAL][i*D+d]*a.qh[i]/xi;
   const T* ni=f[QNORMAL]+i*D;if constexpr(D==2){tau[0]=-ni[1];tau[1]=ni[0];}if constexpr(D==3){tau[0]=ni[1]*ni[2];tau[1]=-ni[0]*ni[2];tau[2]=ni[0]*ni[1];}
   const T rt=warp_compat::minimum_image_displacement<T,D>(a.rx+j*D,target,a.lo,a.hi,a.periodic,xjt);T nd=T(0),td=T(0),nn=T(0);for(int d=0;d<D;++d){nd+=ni[d]*xjt[d];td+=tau[d]*xjt[d];nn+=ni[d]*ni[d];}
   const T limit=std::sqrt(T(2))*h/xi;const bool first=r>=limit&&rt<=h/xi;const bool second=r<limit&&std::abs(nd)+std::abs(td)<h/xi;
   if((first||second)&&!self&&std::sqrt(nn)>T(.5))sum.values[0]+=T(1);
  }else{
   if(f[MASK][i]>T(.5)||f[RMASK][j]<=T(.5))return;
   if(r>=a.radius(i,j)&&!self)return;
   if(r<sum.best){sum.best=r;sum.winner=j;}
  }
 }
 SPH_HD void finish(const Query& q,const Accumulator& sum)const{
  const auto i=q.index;
  if constexpr(Mode==0)for(int d=0;d<D;++d)vector[i*D+d]=sum.values[d];
  else if constexpr(Mode==3){scalar[i]=sum.values[0];for(int d=0;d<D;++d)vector[i*D+d]=q.cover[d];}
  else if constexpr(Mode==5){scalar[i]=f[MASK][i]>T(.5)?T(0):sum.best;for(int d=0;d<D;++d)vector[i*D+d]=sum.winner>=0?f[RNORMAL][sum.winner*D+d]:f[QNORMAL][i*D+d];}
  else scalar[i]=sum.values[0];
 }
};
template<class T,int D>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
struct Rows{const Buffers& b;
 template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D,Mode> op{};op.a=a;op.normalization=T(b.normalization);op.threshold=T(b.threshold);op.row_start=b.row_start;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);op.scalar=b.outputs[0].mutable_data_ptr<T>();op.vector=b.outputs[1].mutable_data_ptr<T>();neighborhood::launch_serial_csr(n,op,Loader<T,D>{a},a,launch);}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{switch(b.mode){case 0:typed<T,D,0>(n,a,launch);break;case 1:typed<T,D,1>(n,a,launch);break;case 2:typed<T,D,2>(n,a,launch);break;case 3:typed<T,D,3>(n,a,launch);break;case 4:typed<T,D,4>(n,a,launch);break;case 5:typed<T,D,5>(n,a,launch);break;}}
};
}
