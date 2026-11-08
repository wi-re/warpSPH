#pragma once
#include "nt_vsig.h"
#include "native/csrc/warp_gradient.h"
namespace sph_native::frontend::shock {
struct EntropyBuffers{Buffers primal;Tensors grid;double width;int radius;Tensor bar;Tensors directions,gradients;int64_t mask;int product;bool deterministic;};
template<class T,int D>struct EntropyParticle{T rho,mass,velocity[D],sound,alpha,pressure,entropy;};
template<class T,int D>SPH_HD T entropy_signal(const T (&dx)[D],T radius,const T (&qvel)[D],const T (&rvel)[D],T ci,T cj){T dot(0);for(int d=0;d<D;++d)dot+=(qvel[d]-rvel[d])*dx[d];return ci+cj-T(3)*(dot/radius);}
template<class T,int D>SPH_HD T entropy_pair(const EntropyParticle<T,D>& q,const EntropyParticle<T,D>& r,const T (&dx)[D],T radius,const T (&gradient)[D],T gamma){
 using std::abs;using std::pow;
 const T signal=entropy_signal(dx,radius,q.velocity,r.velocity,q.sound,r.sound);
 const T contrast=abs(q.pressure-r.pressure)/(q.pressure+r.pressure+T(1e-14));T dot(0);for(int d=0;d<D;++d)dot+=gradient[d]*dx[d];const T K=dot/radius;
 const T rho=T(.5)*(q.rho+r.rho),alpha=T(.5)*(q.alpha+r.alpha);
 const T denominator=q.rho>T(1e-14)?q.rho:T(1e-14),ratio=pow(r.rho/denominator,gamma-T(1));
 return (r.mass/rho)*alpha*signal*contrast*(q.entropy-r.entropy*ratio)*K;
}
template<class T,int D,class Source,int Product>struct EntropyRow{
 RowArgs<T,D> a;const T* f[FIELDS];Source source;T gamma,norm;int64_t row_start,rows,mask;bool deterministic;
 const T *bar,*directions[SignalSlots];T *gradients[SignalSlots],*out;
 SPH_HD void add(int k,int64_t at,T value)const{if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}
 SPH_HD T pair(int64_t i,int64_t j,const T (&raw)[D])const{
  using Trace=pair_ad::Trace<T,768>;using Storage=std::conditional_t<Product!=0,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Product!=0)trace=&storage;
  using S=std::conditional_t<Product==0,T,pair_ad::Number<T,true,768>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at){return leaf(f[k][at],OUTPUT+k,at);};
  S dx[D],squared(0);for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];squared+=dx[d]*dx[d];}
  using std::sqrt;const S radius=sqrt(squared),hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  auto load=[&](int64_t at,bool ref){EntropyParticle<S,D> q{};q.rho=field(ref?RRHO:QRHO,at);q.mass=ref?leaf(a.mass[at],MASS,at):S(0);q.sound=field(ref?RCS:QCS,at);q.alpha=field(ref?RALPHA:QALPHA,at);q.pressure=field(ref?RP:QP,at);q.entropy=field(ref?RENT:QENT,at);for(int d=0;d<D;++d)q.velocity[d]=field(ref?RVEL:QVEL,at*D+d);return q;};
  auto one_gradient=[&](const S (&delta)[D],S h,S (&g)[D]){
   if constexpr(Product==0)reference_gradient<T,D>(delta,radius,h,a.kernel,T(1),g);
   else{T d[D],value[D]={},w=0,raw_g[D]={},wx[D]={},wh=0,gx[D*D]={},gh[D]={};for(int c=0;c<D;++c)d[c]=delta[c].v;
    reference_gradient<T,D>(d,radius.v,h.v,a.kernel,T(1),value);warp_compat::kernel_derivatives<T,D>(d,radius.v,h.v,a.kernel,w,raw_g,wx,wh,gx,gh);
    S inputs[D+1];for(int c=0;c<D;++c)inputs[c]=delta[c];inputs[D]=h;
    for(int c=0;c<D;++c){T partial[D+1];for(int e=0;e<D;++e)partial[e]=gx[c*D+e];partial[D]=gh[c];g[c]=pair_ad::primitive(value[c],inputs,partial);}
   }
  };
  S gradient[D];if(a.support==14||a.support==15){S left[D],right[D],reverse[D];one_gradient(dx,hi,left);if(a.support==15){for(int c=0;c<D;++c)reverse[c]=-dx[c];one_gradient(reverse,hj,right);for(int c=0;c<D;++c)gradient[c]=S(norm)*((left[c]-right[c])/S(2));}else{one_gradient(dx,hj,right);for(int c=0;c<D;++c)gradient[c]=S(norm)*((left[c]+right[c])/S(2));}}
  else{const S h=pairwise_support(hi,hj,a.support);one_gradient(dx,h,gradient);for(int c=0;c<D;++c)gradient[c]*=S(norm);}
  const auto query=load(i,false);const auto reference=load(j,true);
  const S value=entropy_pair<S,D>(query,reference,dx,radius,gradient,S(gamma));
  if constexpr(Product==0)return value;
  else if constexpr(Product==1){value.seed(bar?bar[i]:T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}return T(0);}
  else {
   // Project the bounded pair-local Jacobian onto the supplied direction.
   // Only directed inputs are traced; unrelated singular partials are absent.
   value.seed(T(1));trace->reverse();T tangent(0);
   for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];tangent+=trace->nodes[l.node].bar*directions[l.slot][l.at];}
   return tangent;
  }
 }
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;T total(0),local(0);int64_t group=-1;
  signal_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){
   if(current!=group){total+=local;local=T(0);group=current;}
   const auto j=edge.reference;if(j==i+row_start||!reference_allowed(a.rkind[j],a.direction))return;T dx[D],qv[D],rv[D];const T r=warp_compat::displacement(a,i,j,dx);if(r>=a.radius(i,j)||r<=T(0))return;
   for(int c=0;c<D;++c){qv[c]=f[QVEL][i*D+c];rv[c]=f[RVEL][j*D+c];}if(entropy_signal(dx,r,qv,rv,f[QCS][i],f[RCS][j])<=T(0))return;
   local+=pair(i,j,dx);
  });if constexpr(Product!=1)out[i]=total+local;
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct EntropyRows{
 const EntropyBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  EntropyRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.gamma=T(b.primal.gamma);row.norm=T(b.primal.normalization);row.row_start=b.primal.row_start;row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.primal.output.mutable_data_ptr<T>():nullptr;
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);if constexpr(Product!=0)for(int k=0;k<SignalSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
