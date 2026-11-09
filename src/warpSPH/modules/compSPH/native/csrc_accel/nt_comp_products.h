#pragma once
#include "nt_comp.h"
#include "modules/deltaSPH/native/csrc_diffusion/nt_density_kernel.h"
#include "math/pair_ad.h"
#include "execution/atomic.h"
#include <type_traits>
namespace sph_native::frontend::comp {
using delta::density_gradient_value;using delta::density_gradient_partials;
constexpr int ForceFields=FIELDS+2,ForceSlots=OUTPUT+ForceFields;
struct ForceBuffers{Buffers primal;Tensors energies,bars,directions,gradients;int product;int64_t mask;bool deterministic;};
template<class T,int D,class Source,int Product>struct ForceRow{
 RowArgs<T,D> a;const T* f[ForceFields];Source source;Parameters p;T normalization;int64_t rows,mask;bool deterministic;
 const T *bars[4],*directions[ForceSlots];T *gradients[ForceSlots],*out[4];
 SPH_HD void add(int k,int64_t at,T value)const{if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}
 // The selected Wendland inverse-radius laws have conditioned position
 // pullbacks even at ordinary scales. Recompute only their smooth local
 // differential in double; all primal values and returned tensors stay T.
 SPH_HD bool regular_pair(int64_t i,int64_t j)const{
  if(a.kernel!=0||(p.pi.term!=1&&p.pi.term!=11))return false;
  const T h=a.qh[i],hj=a.rh[j],ri=f[QRHO][i],rj=f[RRHO][j],eps=T(1e-7),margin=T(8)*std::numeric_limits<T>::epsilon();
  T dx[D];const T r=warp_compat::displacement(a,i,j,dx);
  if(!(h>T(0)&&hj>T(0)&&ri>T(0)&&rj>T(0)&&r>eps*(T(1)+margin)&&r/h>eps*(T(1)+margin)&&r/hj>eps*(T(1)+margin)))return false;
  if(!(std::abs(r/h-T(1))>margin*(T(1)+std::abs(r/h))&&std::abs(r/hj-T(1))>margin*(T(1)+std::abs(r/hj))))return false;
  auto scale=[](T v){return std::isfinite(v)&&v>=std::numeric_limits<T>::min();};
  if(!scale(ri*ri)||!scale(rj*rj)||!scale(power<T,D>(h,D+2))||!scale(power<T,D>(hj,D+2)))return false;
  auto finite=[&](int k,int64_t at){return !f[k]||std::isfinite(f[k][at]);};
  if(!std::isfinite(a.mass[j])||!finite(VOLUME,j)||!finite(QOMEGA,i)||!finite(ROMEGA,j)||!finite(QP,i)||!finite(RP,j)||
     !finite(QCS,i)||!finite(RCS,j)||!finite(QALPHA,i)||!finite(RALPHA,j)||!finite(A,i)||
     !std::isfinite(p.pi.cs)||!std::isfinite(p.pi.linear)||!std::isfinite(p.pi.quadratic))return false;
  double ux=0;T original_ux=0;
  for(int d=0;d<D;++d){
   if(!finite(QVEL,i*D+d)||!finite(RVEL,j*D+d)||!finite(B,i*D+d)||!finite(GA,i*D+d))return false;
   double exact=double(a.qx[i*D+d])-double(a.rx[j*D+d]);
   if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-dx[d])/(a.hi[d]-a.lo[d]));
    if(!std::isfinite(winding)||std::abs(winding)>T(1<<24))return false;
    exact+=double(winding)*(double(a.lo[d])-double(a.hi[d]));
   }
   if(!std::isfinite(exact)||std::abs(exact-double(dx[d]))>double(margin)*double(r))return false;
   ux+=(double(f[QVEL][i*D+d])-double(f[RVEL][j*D+d]))*exact;
   original_ux+=(f[QVEL][i*D+d]-f[RVEL][j*D+d])*dx[d];
  }
  if(p.pi.monaghan&&((ux>0)!=(original_ux>T(0))))return false;
  for(int d=0;d<D*D;++d)if(!finite(GB,i*D*D+d)||!finite(L,i*D*D+d))return false;
  ForceRow<T,D,Source,0> original{};original.a=a;original.p=p;original.normalization=normalization;
  for(int k=0;k<ForceFields;++k)original.f[k]=f[k];
  T ap[D],av[D],heat;original.template pair_impl<T>(i,j,0,ap,av,heat);
  for(int d=0;d<D;++d)if(!std::isfinite(ap[d])||!std::isfinite(av[d]))return false;
  return std::isfinite(heat);
 }
 SPH_HD void pair(int64_t i,int64_t j,int64_t edge,T (&ap)[D],T (&av)[D],T& heat)const{
  if constexpr(sizeof(T)==4&&Product!=0)if(regular_pair(i,j)){pair_impl<double>(i,j,edge,ap,av,heat);return;}
  pair_impl<T>(i,j,edge,ap,av,heat);
 }
 template<class U>SPH_HD void pair_impl(int64_t i,int64_t j,int64_t edge,T (&ap)[D],T (&av)[D],T& heat)const{
  constexpr bool Reverse=Product==1;constexpr bool Wide=sizeof(U)>sizeof(T);constexpr int Nodes=Wide?1024:4096;using Trace=pair_ad::Trace<U,Nodes>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,U,pair_ad::Number<U,Reverse,Nodes>>;
  auto leaf=[&](U value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at)->S{return f[k]?leaf(f[k][at],OUTPUT+k,at):S(0);};
  T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],squared(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else if constexpr(sizeof(U)==sizeof(T))dx[d].v=raw[d];squared+=dx[d]*dx[d];}
  using std::sqrt;const S radius=sqrt(squared),hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  auto gradient=[&](const S (&delta)[D],S h,S (&g)[D]){
   S w(0);U d[D];for(int c=0;c<D;++c){if constexpr(Product==0)d[c]=delta[c];else d[c]=delta[c].v;}
   U r,hv;if constexpr(Product==0){r=radius;hv=h;}else{r=radius.v;hv=h.v;}
   U value[D]={},weight=0,wx[D]={},wh=0;density_gradient_value<U,D>(d,r,hv,a.kernel,value);
   if(f[A])warp_compat::value_derivatives<U,D>(d,r,hv,a.kernel,weight,wx,wh);
   if constexpr(Product==0){w=weight;for(int c=0;c<D;++c)g[c]=value[c];}
   else{U gx[D*D]={},gh[D]={};density_gradient_partials<U,D,T>(d,r,hv,a.kernel,gx,gh);
    S inputs[D+1];for(int c=0;c<D;++c)inputs[c]=delta[c];inputs[D]=h;
    U partial[D+1];for(int c=0;c<D;++c)partial[c]=wx[c];partial[D]=wh;w=f[A]?pair_ad::primitive(weight,inputs,partial):S(0);
    for(int c=0;c<D;++c){for(int e=0;e<D;++e)partial[e]=gx[c*D+e];partial[D]=gh[c];g[c]=pair_ad::primitive(value[c],inputs,partial);}
   }
  w*=S(normalization);for(int c=0;c<D;++c)g[c]*=S(normalization);
  if(f[A]){const S coefficient=field(A,i),Aw=coefficient*w;S polynomial(1),Bv[D],gradA[D],gradB[D*D];
   for(int c=0;c<D;++c){Bv[c]=field(B,i*D+c);polynomial+=Bv[c]*dx[c];gradA[c]=field(GA,i*D+c);}
   for(int c=0;c<D*D;++c)gradB[c]=field(GB,i*D*D+c);
   for(int c=0;c<D;++c){S product(0);for(int e=0;e<D;++e)product+=gradB[c*D+e]*dx[e];g[c]=Aw*Bv[c]+(coefficient*polynomial)*g[c]+(polynomial*w)*gradA[c]+Aw*product;}
  }
  if(f[L]){S corrected[D];for(int c=0;c<D;++c){corrected[c]=S(0);for(int e=0;e<D;++e)corrected[c]+=field(L,i*D*D+c*D+e)*g[e];}for(int c=0;c<D;++c)g[c]=corrected[c];}
  };
  S gi[D],gj[D];gradient(dx,hi,gi);gradient(dx,hj,gj);
  const S rhoi=field(QRHO,i),rhoj=field(RRHO,j),mass=leaf(a.mass[j],MASS,j),fallback=mass/rhoj,volume=f[VOLUME]?field(VOLUME,j):fallback;
  S vi[D],vj[D],velocity[D],ux(0);for(int c=0;c<D;++c){vi[c]=field(QVEL,i*D+c);vj[c]=field(RVEL,j*D+c);velocity[c]=vj[c]-vi[c];ux+=(vi[c]-vj[c])*dx[c];}
  const S Pi=f[QP]?field(QP,i):S(0),Pj=f[RP]?field(RP,j):S(0);
  dissipation::Pair<S> pair{radius,ux,hi,hj,rhoi,rhoj,f[QCS]?field(QCS,i):S(p.pi.cs),f[RCS]?field(RCS,j):S(p.pi.cs),f[QALPHA]?field(QALPHA,i):S(1),f[RALPHA]?field(RALPHA,j):S(1),Pi,Pj,
   S(kernel_scale<T,D>(a.kernel)),S(p.pi.correct_xi?packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel):T(1)),D,f[QP]!=nullptr};
  const S mean=S(.5)*(rhoi+rhoj);
  auto viscosity=[&](bool use_j){
   if constexpr(!Wide)return dissipation::pi(pair,p.pi,use_j);
   else{
    const S h=S(.5)*(hi+hj),c=S(.5)*(pair.ci+pair.cj);
    const auto co=dissipation::coefficients(S(.5)*(pair.ai+pair.aj),S(p.pi.linear),S(p.pi.quadratic),p.pi);
    const S factor=h/pair.xi/(radius+S(1e-14)*h);
    S signal=co.linear*c;if(p.pi.term==11)signal-=co.quadratic*(ux/(radius+S(1e-14)*h))*factor;
    S value=rhoj/(p.pi.term==11?(use_j?rhoj:rhoi):mean)*signal*factor;
    if(p.pi.monaghan&&ux>S(0))value=S(0);return value;
   }
  };
  const S pii=viscosity(false)*(mean/rhoi),pij=viscosity(true)*(mean/rhoj);
  const S pt=Pi/(rhoi*rhoi)/(f[QOMEGA]?field(QOMEGA,i):S(1)),ptj=Pj/(rhoj*rhoj)/(f[ROMEGA]?field(ROMEGA,j):S(1));
  const auto value=comp_flux(pt,ptj,mass,volume,pii,pij,-ux/(radius+S(1e-14)*hi),gi,gj,velocity,true,p.heating,rhoj);
  for(int c=0;c<D;++c){ap[c]=T(0);av[c]=T(0);}heat=T(0);
  if constexpr(Product==0){for(int c=0;c<D;++c){ap[c]=value.pressure[c];av[c]=value.viscosity[c];}heat=value.heating;}
  else if constexpr(Product==1){
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
   if constexpr(sizeof(T)==4){
    double wide[Nodes]={};
    auto seed=[&](const S& value,T bar){if(value.node>=0)wide[value.node]+=double(bar);};
for(int c=0;c<D;++c){const T row=bars[0]?bars[0][i*D+c]:T(0);seed(value.pressure[c],row);seed(value.viscosity[c],row);
    if(p.retain){seed(value.pressure[c],bars[1]?bars[1][edge*D+c]:T(0));seed(value.viscosity[c],bars[2]?bars[2][edge*D+c]:T(0));}}
   seed(value.heating,bars[3]?bars[3][i]:T(0));trace->reverse(wide);for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,T(wide[l.node]));}
   }else{
#endif
   for(int c=0;c<D;++c){const T row=bars[0]?bars[0][i*D+c]:T(0);value.pressure[c].seed(row);value.viscosity[c].seed(row);
    if(p.retain){value.pressure[c].seed(bars[1]?bars[1][edge*D+c]:T(0));value.viscosity[c].seed(bars[2]?bars[2][edge*D+c]:T(0));}}
   value.heating.seed(bars[3]?bars[3][i]:T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
   }
#endif
  }else{for(int c=0;c<D;++c){ap[c]=value.pressure[c].d;av[c]=value.viscosity[c].d;}heat=value.heating.d;}
 }
 SPH_HD void row(int64_t i)const{if(!query_allowed(a.qkind[i],a.direction))return;T total[D]={},rate(0);
  source.each(i,0,1,[&](neighborhood::Neighbor edge){if(!reference_allowed(a.rkind[edge.reference],a.direction))return;T ap[D],av[D],h;pair(i,edge.reference,edge.edge,ap,av,h);
   if constexpr(Product!=1){for(int c=0;c<D;++c){total[c]+=ap[c]+av[c];if(p.retain){out[1][edge.edge*D+c]=ap[c];out[2][edge.edge*D+c]=av[c];}}rate+=h;}
  });if constexpr(Product!=1){for(int c=0;c<D;++c)out[0][i*D+c]=total[c];out[3][i]=rate;}
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct ForceRows{
 const ForceBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  ForceRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.p=b.primal.p;row.normalization=T(b.primal.p.normalization);row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;
  for(int k=0;k<4;++k){row.bars[k]=ptr<T>(b.bars[k]);row.out[k]=Product!=1?b.primal.outputs[k].mutable_data_ptr<T>():nullptr;}
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);for(int k=0;k<2;++k)row.f[FIELDS+k]=ptr<T>(b.energies[k]);
  if constexpr(Product!=0)for(int k=0;k<ForceSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
