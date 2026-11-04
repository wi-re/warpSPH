#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "util/directionality.h"
#include "modules/dissipation/native/csrc_pi/nt_pi.h"
#include "modules/crk/native/csrc_accel/nt_accel_pair.h"
namespace sph_native::frontend::comp {
enum Field{QM,QRHO,RRHO,VOLUME,A,B,GA,GB,L,QOMEGA,ROMEGA,QVEL,RVEL,QCS,RCS,QALPHA,RALPHA,QP,RP,HALF,FINAL_HALF,DT,WORK,FIELDS};
struct Parameters{dissipation::Parameters pi;double gamma,weight,normalization;int mode;int64_t row_start;bool heating,retain,add,reduce;};
struct Buffers{Tensors fields,outputs;Parameters p;};
template<class T,int D>struct Query{int64_t index;T rho,h,mass,pressure,omega;crk::Coefficients<T,D,true> correction;};
template<class T,int D>struct Pair{T pressure[D],viscosity[D],heating=T(0);};
template<class T,int D>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T *accel,*pressure,*viscosity,*rate,*work;Parameters p;
 using Accumulator=neighborhood::Sums<T,D+1>;
 SPH_HD bool allowed(int64_t i)const{return p.mode==1||query_allowed(a.qkind[i],a.direction);}
 SPH_HD Query<T,D> prepare(int64_t i)const{return {i,f[QRHO][i],a.qh[i],f[QM][i],f[QP]?f[QP][i]:T(0),f[QOMEGA]?f[QOMEGA][i]:T(1),crk::prepare<T,D,true>({f[A],f[B],f[GA],f[GB]},i)};}
 SPH_HD Accumulator identity(const Query<T,D>&)const{return {};}
 SPH_HD void gradient(const Query<T,D>& q,const T (&dx)[D],T radius,T h,T (&out)[D])const{
  T w,radial,raw[D];kernel_pair_value<T,D>(radius,h,a.kernel,w,radial);
  w*=T(p.normalization);radial*=T(p.normalization)*warp_compat::gradient_scale(radius);
  crk::gradient(q.correction,dx,w,radial,raw);
  if(f[L])for(int d=0;d<D;++d){out[d]=T(0);for(int c=0;c<D;++c)out[d]+=f[L][q.index*D*D+d*D+c]*raw[c];}
  else for(int d=0;d<D;++d)out[d]=raw[d];
 }
 SPH_HD Pair<T,D> pair(const Query<T,D>& q,int64_t j)const{
  const auto i=q.index;T dx[D],gi[D],gj[D];const T r=warp_compat::displacement(a,i,j,dx),rhoj=f[RRHO][j],hj=a.rh[j];
  T ux=T(0),dot=T(0);for(int d=0;d<D;++d)ux+=(f[QVEL][i*D+d]-f[RVEL][j*D+d])*dx[d];
  dissipation::Pair<T> v{r,ux,q.h,hj,q.rho,rhoj,f[QCS]?f[QCS][i]:T(p.pi.cs),f[RCS]?f[RCS][j]:T(p.pi.cs),
   f[QALPHA]?f[QALPHA][i]:T(1),f[RALPHA]?f[RALPHA][j]:T(1),q.pressure,f[RP]?f[RP][j]:T(0),kernel_scale<T,D>(a.kernel),
   p.pi.correct_xi?packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel):T(1),D,f[QP]!=nullptr};
  const T mean=T(.5)*(q.rho+rhoj),pii=dissipation::pi(v,p.pi,false)*(mean/q.rho),pij=dissipation::pi(v,p.pi,true)*(mean/rhoj);
  const T volume=f[VOLUME]?f[VOLUME][j]:a.mass[j]/rhoj;
  const T pt=q.pressure/(q.rho*q.rho)/q.omega,ptj=v.Pj/(rhoj*rhoj)/(f[ROMEGA]?f[ROMEGA][j]:T(1));
  Pair<T,D> out{};
  if(p.mode==2){
   T w,radial,raw[D];pair_kernel(a,i,j,r,w,radial);w*=T(p.normalization);radial*=T(p.normalization)*warp_compat::gradient_scale(r);
   crk::gradient(q.correction,dx,w,radial,raw);
   if(f[L])for(int d=0;d<D;++d){gi[d]=T(0);for(int c=0;c<D;++c)gi[d]+=f[L][i*D*D+d*D+c]*raw[c];}
   else for(int d=0;d<D;++d)gi[d]=raw[d];
  }else{gradient(q,dx,r,q.h,gi);gradient(q,dx,r,hj,gj);}
  const T mu=-ux/(r+T(1e-14)*q.h);
  for(int d=0;d<D;++d){
   dot+=(f[RVEL][j*D+d]-f[QVEL][i*D+d])*gi[d];
   if(p.mode!=2){const T g=T(.5)*(gi[d]+gj[d]);out.pressure[d]=-(pt*g+ptj*g)*a.mass[j];out.viscosity[d]=-T(.5)*(pii*g+pij*g)*volume*mu;}
  }
  if(p.heating||p.mode==2)out.heating=-volume*pt*rhoj*dot-T(.5)*volume*pii*mu*dot;
  return out;
 }
 SPH_HD void interact(const Query<T,D>& q,int64_t j,neighborhood::Neighbor edge,Accumulator& sum)const{
  const auto result=pair(q,j);
  if(p.mode!=1){
   for(int d=0;d<D;++d){sum.values[d]+=result.pressure[d]+result.viscosity[d];if(p.retain){pressure[edge.edge*D+d]=result.pressure[d];viscosity[edge.edge*D+d]=result.viscosity[d];}}
   sum.values[D]+=result.heating;
  }else{
   const auto i=q.index+p.row_start;T estimate=T(0);
   for(int d=0;d<D;++d)estimate+=(f[HALF][j*D+d]-f[HALF][i*D+d])*(result.pressure[d]+result.viscosity[d]);
   estimate=q.mass*estimate*f[DT][0];
   const T fraction=crk_force::entropy_fraction(q.pressure,q.rho,T(p.gamma),f[RP][j],f[RRHO][j],T(p.gamma),estimate);
   for(int d=0;d<D;++d){const T weighted=T(p.weight)*(fraction*(result.pressure[d]+result.viscosity[d]));
    if(p.reduce)sum.values[D]+=(f[FINAL_HALF][j*D+d]-f[FINAL_HALF][i*D+d])*weighted;
    else if(p.add)work[edge.edge*D+d]+=weighted;else work[edge.edge*D+d]=weighted;}
  }
 }
 SPH_HD void finish(const Query<T,D>& q,const Accumulator& sum)const{if(p.mode==0)for(int d=0;d<D;++d)accel[q.index*D+d]=sum.values[d];rate[q.index]=sum.values[D];}
};
template<class T,int D>struct Loader{RowArgs<T,D> a;int mode;SPH_HD bool allowed(int64_t j)const{return mode==1||reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{
 const Buffers& b;
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{
  Operator<T,D> op{};op.a=a;op.p=b.p;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);
  op.accel=b.outputs[0].mutable_data_ptr<T>();op.pressure=b.outputs[1].mutable_data_ptr<T>();op.viscosity=b.outputs[2].mutable_data_ptr<T>();op.rate=b.outputs[3].mutable_data_ptr<T>();
  op.work=b.fields[WORK].defined()?b.fields[WORK].mutable_data_ptr<T>():nullptr;
  Executor{}(n,op,Loader<T,D>{a,b.p.mode},a,launch);
 }
};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
