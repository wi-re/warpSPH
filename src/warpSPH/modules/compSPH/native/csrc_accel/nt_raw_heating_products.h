#pragma once
#include "nt_comp.h"
#include "modules/deltaSPH/native/csrc_diffusion/nt_density_kernel.h"
#include "math/pair_ad.h"
#include "nt_comp_stability.h"
#include "execution/atomic.h"
#include <type_traits>
namespace sph_native::frontend::comp {
using delta::density_gradient_value;using delta::density_gradient_partials;
constexpr int RawHeatingFields=FIELDS+2,RawHeatingSlots=OUTPUT+RawHeatingFields;
struct RawHeatingBuffers{Buffers primal;Tensors energies,bars,directions,gradients;int product,lanes;int64_t mask;bool deterministic;};
template<class T,int D,class Source,int Product>struct RawHeatingRow{
 RowArgs<T,D> a;const T* f[RawHeatingFields];Source source;Parameters p;T normalization;int64_t rows,mask;bool deterministic;int lanes;
 const T *bar,*directions[RawHeatingSlots];T *gradients[RawHeatingSlots],*out;
 SPH_HD void add(int k,int64_t at,T value)const{if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}
 SPH_HD void pair(int64_t i,int64_t j,T& heat,T& pressure_bar)const{
  constexpr bool Reverse=Product==1;using Trace=pair_ad::Trace<T,2048>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pair_ad::Number<T,Reverse,2048>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at)->S{return f[k]?leaf(f[k][at],OUTPUT+k,at):S(0);};
  T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],squared(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];squared+=dx[d]*dx[d];}
  using std::sqrt;const S radius=sqrt(squared),hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  auto kernel=[&](const S (&delta)[D],S h,S& w,S (&g)[D]){T d[D];for(int c=0;c<D;++c){if constexpr(Product==0)d[c]=delta[c];else d[c]=delta[c].v;}
   T r,hv;if constexpr(Product==0){r=radius;hv=h;}else{r=radius.v;hv=h.v;}
   T value[D]={},weight=0,wx[D]={},wh=0;density_gradient_value<T,D>(d,r,hv,a.kernel,value);
   if(f[A])warp_compat::value_derivatives<T,D>(d,r,hv,a.kernel,weight,wx,wh);
   if constexpr(Product==0){w=weight;for(int c=0;c<D;++c)g[c]=value[c];}
   else{T gx[D*D]={},gh[D]={};density_gradient_partials<T,D>(d,r,hv,a.kernel,gx,gh);
    S inputs[D+1];for(int c=0;c<D;++c)inputs[c]=delta[c];inputs[D]=h;
    T partial[D+1];for(int c=0;c<D;++c)partial[c]=wx[c];partial[D]=wh;w=f[A]?pair_ad::primitive(weight,inputs,partial):S(0);
    for(int c=0;c<D;++c){for(int e=0;e<D;++e)partial[e]=gx[c*D+e];partial[D]=gh[c];g[c]=pair_ad::primitive(value[c],inputs,partial);}
   }
  };
  S w(0),g[D];if(a.support==14||a.support==15){S left[D],right[D],reverse[D],wi(0),wj(0);kernel(dx,hi,wi,left);
   if(a.support==15){for(int c=0;c<D;++c)reverse[c]=-dx[c];kernel(reverse,hj,wj,right);for(int c=0;c<D;++c)g[c]=(left[c]-right[c])/S(2);}
   else{kernel(dx,hj,wj,right);for(int c=0;c<D;++c)g[c]=(left[c]+right[c])/S(2);}w=(wi+wj)/S(2);
  }else kernel(dx,pairwise_support(hi,hj,a.support),w,g);
  w*=S(normalization);for(int c=0;c<D;++c)g[c]*=S(normalization);
  if(f[A]){const S coefficient=field(A,i),Aw=coefficient*w;S polynomial(1),Bv[D],gradA[D],gradB[D*D];
   for(int c=0;c<D;++c){Bv[c]=field(B,i*D+c);polynomial+=Bv[c]*dx[c];gradA[c]=field(GA,i*D+c);}
   for(int c=0;c<D*D;++c)gradB[c]=field(GB,i*D*D+c);
   for(int c=0;c<D;++c){S product(0);for(int e=0;e<D;++e)product+=gradB[c*D+e]*dx[e];g[c]=Aw*Bv[c]+(coefficient*polynomial)*g[c]+(polynomial*w)*gradA[c]+Aw*product;}
  }
  if(f[L]){S corrected[D];for(int c=0;c<D;++c){corrected[c]=S(0);for(int e=0;e<D;++e)corrected[c]+=field(L,i*D*D+c*D+e)*g[e];}for(int c=0;c<D;++c)g[c]=corrected[c];}
  const S rhoi=field(QRHO,i),rhoj=field(RRHO,j),mass=leaf(a.mass[j],MASS,j),fallback=mass/rhoj,volume=f[VOLUME]?field(VOLUME,j):fallback;
  S vi[D],vj[D],velocity[D],ux(0);for(int c=0;c<D;++c){vi[c]=field(QVEL,i*D+c);vj[c]=field(RVEL,j*D+c);velocity[c]=vj[c]-vi[c];ux+=(vi[c]-vj[c])*dx[c];}
  const S Pi=f[QP]?field(QP,i):S(0),Pj=f[RP]?field(RP,j):S(0);
  dissipation::Pair<S> pair{radius,ux,hi,hj,rhoi,rhoj,f[QCS]?field(QCS,i):S(p.pi.cs),f[RCS]?field(RCS,j):S(p.pi.cs),f[QALPHA]?field(QALPHA,i):S(1),f[RALPHA]?field(RALPHA,j):S(1),Pi,Pj,
   S(kernel_scale<T,D>(a.kernel)),S(p.pi.correct_xi?packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel):T(1)),D,f[QP]!=nullptr};
  const S mean=S(.5)*(rhoi+rhoj),correction_i=mean/rhoi,correction_j=mean/rhoj;
  const S pii=dissipation::pi(pair,p.pi,false)*correction_i;
  S pt;
  if constexpr(Product==1){
   const T rho=f[QRHO][i],pressure=f[QP]?f[QP][i]:T(0),omega=f[QOMEGA]?f[QOMEGA][i]:T(1);
   const int64_t pressure_mask=(int64_t(1)<<(OUTPUT+QRHO))|(int64_t(1)<<(OUTPUT+QP))|(int64_t(1)<<(OUTPUT+QOMEGA));
   pt=S::leaf(pressure/(rho*rho)/omega,T(0),trace,RawHeatingSlots,i,bool(mask&pressure_mask));
  }else pt=Pi/(rhoi*rhoi)/(f[QOMEGA]?field(QOMEGA,i):S(1));
  const S ptj=Pj/(rhoj*rhoj)/(f[ROMEGA]?field(ROMEGA,j):S(1));
  // The reference evaluates the unused reference pressure/Omega and density
  // correction above. Keep their zero-adjoint replay even though only pt enters.
  S dot(0);for(int c=0;c<D;++c)dot+=velocity[c]*g[c];
  const S mu=-ux/(radius+S(1e-14)*hi);
  S value=-volume*pt*rhoj*dot-S(.5)*volume*pii*mu*dot;
  if constexpr(Product!=0 && sizeof(T)==4)if(!f[VOLUME])value=stable_density_heating(value,pair,p.pi,pt,ptj,mass,mu,dot);
  heat=T(0);
  if constexpr(Product==0)heat=value;
  else if constexpr(Product==1){value.seed(bar?bar[i]:T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];if(l.slot==RawHeatingSlots)pressure_bar+=trace->nodes[l.node].bar;else add(l.slot,l.at,trace->nodes[l.node].bar);}}
  else heat=value.d;
 }
 // Query pressure lives outside each reference lane loop. Reverse each
 // contiguous lane aggregate, including empty lanes and zero seeds.
 SPH_HD void pressure_reverse(int64_t i,T seed)const{
  pair_ad::Trace<T,32> trace;using S=pair_ad::Number<T,true,32>;
  auto field=[&](int k,T fallback)->S{return f[k]?S::leaf(f[k][i],T(0),&trace,OUTPUT+k,i,bool(mask&(int64_t(1)<<(OUTPUT+k)))):S(fallback);};
  const S rho=field(QRHO,T(0)),pressure=field(QP,T(0)),omega=field(QOMEGA,T(1));
  const S pt=pressure/(rho*rho)/omega;pt.seed(seed);trace.reverse();
  for(int k=0;k<trace.inputs;++k){const auto l=trace.leaves[k];add(l.slot,l.at,trace.nodes[l.node].bar);}
 }
 SPH_HD void row(int64_t i)const{if(!query_allowed(a.qkind[i],a.direction))return;T rate(0),pressure_bars[32]={};
  const int64_t count=source.counts[i],chunk=count/lanes+(count%lanes!=0),begin=source.offsets[i];
  source.each(i,0,1,[&](neighborhood::Neighbor edge){if(!reference_allowed(a.rkind[edge.reference],a.direction))return;T h;
   const int lane=Product==1?int((edge.edge-begin)/chunk):0;pair(i,edge.reference,h,pressure_bars[lane]);if constexpr(Product!=1)rate+=h;});
  if constexpr(Product==1)for(int lane=0;lane<lanes;++lane)pressure_reverse(i,pressure_bars[lane]);else out[i]=rate;
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct RawHeatingRows{
 const RawHeatingBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  RawHeatingRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.p=b.primal.p;row.normalization=T(b.primal.p.normalization);row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;row.lanes=b.lanes;
  row.bar=ptr<T>(b.bars[0]);row.out=Product!=1?b.primal.outputs[0].mutable_data_ptr<T>():nullptr;
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);for(int k=0;k<2;++k)row.f[FIELDS+k]=ptr<T>(b.energies[k]);
  if constexpr(Product!=0)for(int k=0;k<RawHeatingSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
