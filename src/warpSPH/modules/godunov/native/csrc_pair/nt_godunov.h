#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "kernels/regularization.h"
#include "util/directionality.h"
#include "modules/dissipation/native/csrc_rates/nt_rates.h"
#include "modules/reconstruction/native/csrc_pair/nt_states.h"
namespace sph_native::frontend::godunov {
enum Field{QRHO,RRHO,QVEL,RVEL,QP,RP,QJ,RJ,QG,RG,QACC,QH,RH,QGRHO,RGRHO,FIELDS};
struct Parameters{double gamma,normalization,width,half_dt,eta_crit,eta_fold,shock;int mode,order,state_limiter,ratio_limiter,solver;bool reconstruct,cubic,clamp,centred;};
struct Buffers{Tensors fields,outputs;Parameters p;int64_t row_start;};
template<class T,int D>SPH_HD T gaussian(T r2,T h){return std::pow(T(3.141592653589793)*h*h,-T(.5)*T(D))*std::exp(-r2/(h*h));}
template<class T>SPH_HD void volumes(T vi,T vj,T di,T dj,T s,T h,bool cubic,T& v2,T& star){
 T A=T(0),B=T(0),diff=vi-vj,C=diff/s,E=T(.5)*(vi+vj);
 if(cubic&&di*dj>=T(0)){A=-T(2)*diff/(s*s*s)+(di+dj)/(s*s);B=T(.5)*(di-dj)/s;C=T(1.5)*diff/s-T(.25)*(di+dj);E=T(.5)*(vi+vj)-T(.125)*(di-dj)*s;}
 const T h2=h*h,h4=h2*h2,h6=h4*h2;
 v2=T(15.0/64.0)*h6*A*A+T(3.0/16.0)*h4*(T(2)*A*C+B*B)+T(.25)*h2*(T(2)*B*E+C*C)+E*E;
 star=(T(15.0/32.0)*h6*A*B+T(3.0/8.0)*h4*(A*E+B*C)+T(.5)*h2*C*E)/v2;
}
template<class T,int D,int Mode>struct Operator{
 RowArgs<T,D> a;const T* f[FIELDS];T *vector,*scalar;Parameters p;int64_t row_start;
 SPH_HD bool allowed(int64_t i)const{return query_allowed(a.qkind[i],a.direction);}
 SPH_HD int64_t prepare(int64_t i)const{return i;}
 SPH_HD neighborhood::Sums<T,D+1> identity(int64_t)const{return {};}
 SPH_HD void interact(int64_t i,int64_t j,neighborhood::Neighbor,neighborhood::Sums<T,D+1>& sum)const{
  if constexpr(Mode!=0)if(i+row_start==j)return;
  T dx[D],n[D];const T r=warp_compat::displacement(a,i,j,dx);T r2=T(0);for(int d=0;d<D;++d)r2+=dx[d]*dx[d];
  if constexpr(Mode==0){const T hi=T(p.width)*f[QH][i],hj=T(p.width)*f[RH][j],wi=r2<T(9)*hi*hi?gaussian<T,D>(r2,hi):T(0),wj=r2<T(9)*hj*hj?gaussian<T,D>(r2,hj):T(0);
   sum.values[D]+=T(.5)*a.mass[j]*(wi+wj);for(int d=0;d<D;++d)sum.values[d]-=T(.5)*a.mass[j]*(T(2)*wi/(hi*hi)+T(2)*wj/(hj*hj))*dx[d];return;
  }else{
   const T rhoi=f[QRHO][i],rhoj=f[RRHO][j],Pi=f[QP][i],Pj=f[RP][j],gamma=T(p.gamma);
   T ui=T(0),uj=T(0),energy=T(0);for(int d=0;d<D;++d){n[d]=dx[d]/(r+T(1e-14)*a.qh[i]);ui+=f[QVEL][i*D+d]*n[d];uj+=f[RVEL][j*D+d]*n[d];T v=f[QVEL][i*D+d];if(p.centred&&p.half_dt>0)v+=T(p.half_dt)*f[QACC][i*D+d];energy+=v*n[d];}
   T right=ui,left=uj,rhoR=rhoi,rhoL=rhoj,PR=Pi,PL=Pj,interface=T(0),K=T(0);
   if constexpr(Mode==2){const T hi=f[QH][i],hj=f[RH][j],wi=r2<T(18)*hi*hi?gaussian<T,D>(r2,T(1.4142135623730951)*hi):T(0),wj=r2<T(18)*hj*hj?gaussian<T,D>(r2,T(1.4142135623730951)*hj):T(0);if(wi+wj<=T(0))return;
    const T vi=T(1)/rhoi,vj=T(1)/rhoj;T di=T(0),dj=T(0);for(int d=0;d<D;++d){di-=n[d]*f[QGRHO][i*D+d]*vi*vi;dj-=n[d]*f[RGRHO][j*D+d]*vj*vj;}T vi2,vj2,si,sj;volumes(vi,vj,di,dj,r,hi,p.cubic,vi2,si);volumes(vi,vj,di,dj,r,hj,p.cubic,vj2,sj);T star=T(.5)*(si+sj);if(p.clamp)star=riemann::max(riemann::min(star,T(.5)*r),-T(.5)*r);interface=star/r;K=vi2*wi/(hi*hi)+vj2*wj/(hj*hj);
   }
   if(p.order>=2){
    if constexpr(Mode==1){if(p.state_limiter==0){     T gi=T(0),gj=T(0);for(int d=0;d<D;++d){T ci=T(0),cj=T(0);for(int c=0;c<D;++c){ci+=f[QJ][i*D*D+d*D+c]*(T(.5)*dx[c]);cj+=f[RJ][j*D*D+d*D+c]*(T(.5)*dx[c]);}gi+=ci*(T(.5)*dx[d]);gj+=cj*(T(.5)*dx[d]);}
     T ri=std::abs(gj)>T(1e-30)?gi/gj:T(1),rj=std::abs(gi)>T(1e-30)?gj/gi:T(1),phi=crk_force::limiter(riemann::min(ri,rj),p.ratio_limiter)*dissipation::taper(dx,a.qh[i],a.rh[j],T(p.eta_crit),T(p.eta_fold));phi=riemann::max(riemann::min(phi,T(1)),T(0));right=left=T(0);
     for(int d=0;d<D;++d){T ji=T(0),jj=T(0);for(int c=0;c<D;++c){ji+=f[QJ][i*D*D+d*D+c]*dx[c];jj+=f[RJ][j*D*D+d*D+c]*dx[c];}right+=(f[QVEL][i*D+d]-T(.5)*phi*ji)*n[d];left+=(f[RVEL][j*D+d]+T(.5)*phi*jj)*n[d];}
     if(p.reconstruct){const T taper=dissipation::taper(dx,a.qh[i],a.rh[j],T(p.eta_crit),T(p.eta_fold));dissipation::pair_scalar<T,D>(rhoi,rhoj,f[QG]+i*2*D,f[RG]+j*2*D,dx,taper,p.ratio_limiter,rhoR,rhoL);dissipation::pair_scalar<T,D>(Pi,Pj,f[QG]+i*2*D+D,f[RG]+j*2*D+D,dx,taper,p.ratio_limiter,PR,PL);}if(rhoR<T(0)){rhoR=rhoi;rhoL=rhoj;PR=Pi;PL=Pj;}
    }}
    if(Mode==2||p.state_limiter!=0){T dui=T(0),duj=T(0),dri=T(0),drj=T(0),dpi=T(0),dpj=T(0);for(int d=0;d<D;++d){T ji=T(0),jj=T(0);for(int c=0;c<D;++c){ji+=f[QJ][i*D*D+d*D+c]*dx[c];jj+=f[RJ][j*D*D+d*D+c]*dx[c];}dui+=n[d]*ji;duj+=n[d]*jj;if(Mode==2||p.reconstruct){dri+=f[QG][i*2*D+d]*dx[d];drj+=f[RG][j*2*D+d]*dx[d];dpi+=f[QG][i*2*D+D+d]*dx[d];dpj+=f[RG][j*2*D+D+d]*dx[d];}}
     reconstruction::states(p.state_limiter,ui,uj,dui,duj,interface,right,left);if(Mode==2||p.reconstruct){reconstruction::states(p.state_limiter,rhoi,rhoj,dri,drj,interface,rhoR,rhoL);reconstruction::states(p.state_limiter,Pi,Pj,dpi,dpj,interface,PR,PL);}
     if(p.shock>0&&T(p.shock)*(uj-ui)>riemann::min(std::sqrt(gamma*Pi/rhoi),std::sqrt(gamma*Pj/rhoj))){right=ui;left=uj;rhoR=rhoi;rhoL=rhoj;PR=Pi;PL=Pj;}
    }
   }
   const auto star=riemann::star(p.solver,rhoL,left,PL,rhoR,right,PR,gamma);
   if constexpr(Mode==1){T w,gi,gj;kernel_pair_value<T,D>(r,a.qh[i],a.kernel,w,gi);kernel_pair_value<T,D>(r,a.rh[j],a.kernel,w,gj);const T radial=T(p.normalization)*warp_compat::gradient_scale(r);T dot=T(0);for(int d=0;d<D;++d){const T force=(gi*radial*dx[d])/(rhoi*rhoi)+(gj*radial*dx[d])/(rhoj*rhoj);sum.values[d]-=a.mass[j]*star.pressure*force;dot+=n[d]*force;}sum.values[D]-=a.mass[j]*star.pressure*(star.velocity-energy)*dot;
   }else{for(int d=0;d<D;++d)sum.values[d]+=a.mass[j]*star.pressure*K*dx[d];sum.values[D]+=a.mass[j]*star.pressure*(star.velocity-energy)*K*r;}
  }
 }
 SPH_HD void finish(int64_t i,const neighborhood::Sums<T,D+1>& sum)const{for(int d=0;d<D;++d)vector[i*D+d]=sum.values[d];scalar[i]=sum.values[D];}
};
template<class T,int D>struct Loader{RowArgs<T,D> a;SPH_HD bool allowed(int64_t j)const{return reference_allowed(a.rkind[j],a.direction);}SPH_HD int64_t load(int64_t j)const{return j;}};
template<class Executor>struct Rows{const Buffers& b;template<class T,int D,int Mode,class Launch>void typed(int64_t n,RowArgs<T,D> a,const Launch& launch)const{Operator<T,D,Mode> op{};op.a=a;op.p=b.p;op.row_start=b.row_start;op.vector=b.outputs[0].mutable_data_ptr<T>();op.scalar=b.outputs[1].mutable_data_ptr<T>();for(int k=0;k<FIELDS;++k)op.f[k]=ptr<T>(b.fields[k]);Executor{}(n,op,Loader<T,D>{a},a,launch);}template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const{switch(b.p.mode){case 0:typed<T,D,0>(n,a,launch);break;case 1:typed<T,D,1>(n,a,launch);break;case 2:typed<T,D,2>(n,a,launch);break;}}};
struct Serial{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
}
