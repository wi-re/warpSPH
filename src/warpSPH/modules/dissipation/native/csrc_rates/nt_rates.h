#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "crk/native/csrc_correction/nt_correction.h"
#include "util/directionality.h"
#include "../csrc_pi/nt_pi.h"
#include "modules/crk/native/csrc_accel/nt_accel_pair.h"
#include "modules/reconstruction/native/csrc_pair/nt_velocity.h"
namespace sph_native::frontend::dissipation {
enum Field{QRHO,RRHO,VOLUME,A,B,GA,GB,L,QVEL,RVEL,QCS,RCS,QALPHA,RALPHA,QP,RP,QENERGY,RENERGY,QJAC,RJAC,QBALS,RBALS,QSTATE,RSTATE,FIELDS};
struct RateParameters{Parameters pi;double eta_crit,eta_fold,balsara_power,normalization,conductivity_scale;int mode,velocity_policy,limiter;bool balsara_pair,reconstruct;};
struct Buffers{Tensors fields;Tensor output;RateParameters p;};
template<class T,int D>SPH_HD T taper(const T (&dx)[D],T hi,T hj,T crit,T fold){
 T ei=T(0),ej=T(0);for(int d=0;d<D;++d){ei+=(dx[d]/hi)*(dx[d]/hi);ej+=(dx[d]/hj)*(dx[d]/hj);}
 const T eta=riemann::min(std::sqrt(ei),std::sqrt(ej));if(eta<crit){const T z=(eta-crit)/fold;return std::exp(-z*z);}return T(1);
}
template<class T,int D>SPH_HD T pair_phi(const T* ji,const T* jj,const T (&dx)[D],T hi,T hj,T crit,T fold,int limiter){
  T gi=T(0),gj=T(0);for(int d=0;d<D;++d){T ci=T(0),cj=T(0);for(int c=0;c<D;++c){ci+=ji[d*D+c]*(T(.5)*dx[c]);cj+=jj[d*D+c]*(T(.5)*dx[c]);}gi+=ci*(T(.5)*dx[d]);gj+=cj*(T(.5)*dx[d]);}
  const T ri=std::abs(gj)>T(1e-30)?gi/gj:T(1),rj=std::abs(gi)>T(1e-30)?gj/gi:T(1);
  T phi=crk_force::limiter(riemann::min(ri,rj),limiter)*taper(dx,hi,hj,crit,fold);phi=riemann::max(riemann::min(phi,T(1)),T(0));
 return phi;
}
template<class T,int D>SPH_HD void pair_velocity(const T* vi,const T* vj,const T* ji,const T* jj,const T (&dx)[D],T hi,T hj,T bi,T bj,const RateParameters& p,T (&out)[D]){
 for(int d=0;d<D;++d)out[d]=vi[d]-vj[d];if(p.velocity_policy==0)return;
 T phi=T(1);
 if(p.velocity_policy!=1){
  phi=pair_phi<T,D>(ji,jj,dx,hi,hj,T(p.eta_crit),T(p.eta_fold),p.limiter);
 }
 if(p.velocity_policy==3){const T b=T(.5)*(bi+bj);if(b>T(0))phi*=T(1)-std::pow(b,T(p.balsara_power));}
 for(int d=0;d<D;++d){T ci=T(0),cj=T(0);for(int c=0;c<D;++c){ci+=ji[d*D+c]*dx[c];cj+=jj[d*D+c]*dx[c];}out[d]=reconstruction::midpoint_velocity_jump(vi[d],vj[d],ci,cj,phi);}
 if(p.velocity_policy==4){T r2=T(0);for(int d=0;d<D;++d)r2+=dx[d]*dx[d];if(r2>T(0)){
  const T r=std::sqrt(r2);T raw=T(0),rec=T(0);for(int d=0;d<D;++d){const T normal=dx[d]/r;raw+=(vi[d]-vj[d])*normal;rec+=out[d]*normal;}
  const T limited=riemann::min(riemann::max(rec,riemann::min(raw,T(0))),riemann::max(raw,T(0)));for(int d=0;d<D;++d)out[d]+=(limited-rec)*(dx[d]/r);
 }}
}
template<class T,int D>SPH_HD void pair_scalar(T si,T sj,const T* gi,const T* gj,const T (&dx)[D],T t,int limiter,T& left,T& right){
 T a=T(0),b=T(0);for(int d=0;d<D;++d){a+=gi[d]*dx[d];b+=gj[d]*dx[d];}
 const T ri=std::abs(b)>T(1e-30)?a/b:T(1),rj=std::abs(a)>T(1e-30)?b/a:T(1);
 const T phi=riemann::max(riemann::min(crk_force::limiter(riemann::min(ri,rj),limiter)*t,T(1)),T(0));
 const T lo=riemann::min(si,sj),hi=riemann::max(si,sj);left=riemann::min(riemann::max(si-T(.5)*phi*a,lo),hi);right=riemann::min(riemann::max(sj+T(.5)*phi*b,lo),hi);
}
template<class T,int D>struct Query{int64_t index;T rho,h;crk::Coefficients<T,D,true> correction;};
template<class T,int D>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T* output;RateParameters p;
 SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
 SPH_HD Query<T,D> prepare(int64_t i)const{return {i,f[QRHO][i],a.qh[i],crk::prepare<T,D,true>({f[A],f[B],f[GA],f[GB]},i)};}
 SPH_HD neighborhood::Sums<T,D> identity(const Query<T,D>&)const{return {};}
 SPH_HD void interact(const Query<T,D>& q,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,D>& out)const{
  const auto i=q.index;T dx[D],gradient[D],raw[D],velocity[D],w,radial;const T radius=warp_compat::displacement(a,i,j,dx),rhoj=f[RRHO][j],hj=a.rh[j];
  const T volume=f[VOLUME]?f[VOLUME][j]:a.mass[j]/rhoj,bi=f[QBALS]?f[QBALS][i]:T(0),bj=f[RBALS]?f[RBALS][j]:T(0);
  if(p.mode!=2&&p.velocity_policy)pair_velocity<T,D>(f[QVEL]+i*D,f[RVEL]+j*D,f[QJAC]+i*D*D,f[RJAC]+j*D*D,dx,q.h,hj,bi,bj,p,velocity);
  else for(int d=0;d<D;++d)velocity[d]=f[QVEL][i*D+d]-f[RVEL][j*D+d];
  T ux=T(0),rawux=T(0);for(int d=0;d<D;++d){ux+=velocity[d]*dx[d];rawux+=(f[RVEL][j*D+d]-f[QVEL][i*D+d])*dx[d];}
  Pair<T> pair{radius,ux,q.h,hj,q.rho,rhoj,f[QCS]?f[QCS][i]:T(p.pi.cs),f[RCS]?f[RCS][j]:T(p.pi.cs),f[QALPHA]?f[QALPHA][i]:T(1),f[RALPHA]?f[RALPHA][j]:T(1),
   f[QP]?f[QP][i]:T(0),f[RP]?f[RP][j]:T(0),kernel_scale<T,D>(a.kernel),p.pi.correct_xi?packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel):T(1),D,f[QP]!=nullptr};
  T rli=T(-1),rlj=T(-1),pli=T(-1),plj=T(-1);
  if(p.mode!=2&&p.reconstruct){const T t=taper(dx,q.h,hj,T(p.eta_crit),T(p.eta_fold));
   pair_scalar<T,D>(q.rho,rhoj,f[QSTATE]+i*2*D,f[RSTATE]+j*2*D,dx,t,p.limiter,rli,rlj);
   pair_scalar<T,D>(pair.Pi,pair.Pj,f[QSTATE]+i*2*D+D,f[RSTATE]+j*2*D+D,dx,t,p.limiter,pli,plj);}
  T value=pi(pair,p.pi,false,p.mode==2,rli,rlj,pli,plj);if(p.mode!=2&&p.balsara_pair)value=value*T(.5)*(bi+bj);
  pair_kernel(a,i,j,radius,w,radial);w*=T(p.normalization);radial*=T(p.normalization)*warp_compat::gradient_scale(radius);crk::gradient(q.correction,dx,w,radial,raw);
  if(f[L])for(int d=0;d<D;++d){gradient[d]=T(0);for(int c=0;c<D;++c)gradient[d]+=f[L][i*D*D+d*D+c]*raw[c];}else for(int d=0;d<D;++d)gradient[d]=raw[d];
  const T den=radius+T(1e-14)*q.h;
  if(p.mode==0)for(int d=0;d<D;++d)out.values[d]+=volume*value*gradient[d]*(ux/den);
  else{T laplacian=T(0);for(int d=0;d<D;++d)laplacian+=gradient[d]*(dx[d]/den);
   if(p.mode==2)out.values[0]+=-T(.5)*volume*value*(f[RENERGY][j]-f[QENERGY][i])*laplacian;
   else{const T raw=rawux/den;const T product=p.velocity_policy?-ux/den*raw:raw*raw;out.values[0]+=-T(.5)*volume*value*product*laplacian;}
  }
 }
 SPH_HD void finish(const Query<T,D>& q,const neighborhood::Sums<T,D>& out)const{if(p.mode==0)for(int d=0;d<D;++d)output[q.index*D+d]=out.values[d];else output[q.index]=out.values[0]*(p.mode==2?T(p.conductivity_scale):T(1));}
};
template<class T,int D>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D> op{};op.a=a;op.p=b.p;for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);op.output=b.output.mutable_data_ptr<T>();Executor{}(n,op,Loader<T,D>{a},a,launch);}};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
