#pragma once
#include "nt_godunov.h"
#include "execution/atomic.h"
#include "kernels/warp_derivatives.h"
#include <type_traits>
namespace sph_native::frontend::godunov {
constexpr int GsphSlots=OUTPUT+FIELDS;
struct GsphBuffers{Buffers primal;Tensors bars,directions,gradients;int64_t mask;bool jvp,deterministic;};
template<class T,int D,class Source,bool Reverse>struct GsphRow{
 RowArgs<T,D> a;const T* f[FIELDS];Source source;Parameters p;int64_t row_start,rows,mask;bool deterministic;
 const T *bars[2],*directions[GsphSlots];T *gradients[GsphSlots],*outputs[2];
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;T sums[D+1]={};
  source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(j==i+row_start||!reference_allowed(a.rkind[j],a.direction))return;
   using Trace=pair_ad::Trace<T,1536>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
   using S=pair_ad::Number<T,Reverse,1536>;
   auto leaf=[&](T value,int k,int64_t at){return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
   auto field=[&](int k,int64_t at){return f[k]?leaf(f[k][at],OUTPUT+k,at):S(0);};
   auto load=[&](int64_t at,bool ref){GsphParticle<S,D> q{};q.h=leaf(ref?a.rh[at]:a.qh[at],ref?sph_native::RH:sph_native::QH,at);q.mass=ref?leaf(a.mass[at],MASS,at):S(0);q.rho=field(ref?RRHO:QRHO,at);q.pressure=field(ref?RP:QP,at);
    for(int d=0;d<D;++d){q.velocity[d]=field(ref?RVEL:QVEL,at*D+d);if(!ref&&p.centred&&p.half_dt>0)q.acceleration[d]=field(QACC,at*D+d);}
    if(p.order>=2){for(int d=0;d<D*D;++d)q.jacobian[d]=field(ref?RJ:QJ,at*D*D+d);if(p.reconstruct)for(int d=0;d<2*D;++d)q.grad[d]=field(ref?RG:QG,at*2*D+d);}return q;};
   T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],squared(0);
   for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}dx[d].v=raw[d];squared+=dx[d]*dx[d];}
   auto gradient=[&](const S (&delta)[D],S radius,S h,S (&out)[D]){
    T d[D],g[D]={},raw_w=0,raw_g[D]={},wx[D]={},wh=0,gx[D*D]={},gh[D]={};for(int c=0;c<D;++c)d[c]=delta[c].v;
    const T norm=T(p.normalization);gsph_gradient<T,D>(d,radius.v,h.v,a.kernel,norm,g);
    warp_compat::kernel_derivatives<T,D>(d,radius.v,h.v,a.kernel,raw_w,raw_g,wx,wh,gx,gh);
    S inputs[D+1];for(int c=0;c<D;++c)inputs[c]=delta[c];inputs[D]=h;
    for(int c=0;c<D;++c){T partial[D+1];for(int e=0;e<D;++e)partial[e]=norm*gx[c*D+e];partial[D]=norm*gh[c];out[c]=pair_ad::primitive(g[c],inputs,partial);}
   };
   const auto pair=gsph_pair<S,D>(load(i,false),load(j,true),dx,pair_ad::sqrt(squared),p,gradient);
   if constexpr(Reverse){for(int d=0;d<D;++d)pair.acceleration[d].seed(bars[0]?bars[0][i*D+d]:T(0));pair.work.seed(bars[1]?bars[1][i]:T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
   else{for(int d=0;d<D;++d)sums[d]+=pair.acceleration[d].d;sums[D]+=pair.work.d;}
  });
  if constexpr(!Reverse){for(int d=0;d<D;++d)outputs[0][i*D+d]=sums[d];outputs[1][i]=sums[D];}
 }
 SPH_HD void operator()(int64_t i)const{if(Reverse&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct GsphRows{
 const GsphBuffers& b;
 template<class T,int D,class Launch,class Source,bool Reverse>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  GsphRow<T,D,Source,Reverse> row{};row.a=a;row.source=source;row.p=b.primal.p;row.row_start=b.primal.row_start;row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);for(int k=0;k<2;++k){row.bars[k]=ptr<T>(b.bars[k]);row.outputs[k]=!Reverse?b.primal.outputs[k].mutable_data_ptr<T>():nullptr;}
  for(int k=0;k<GsphSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Reverse&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{
  if(!b.primal.grid.empty()){auto src=grid::sources(a,b.primal.grid,b.primal.width,b.primal.radius);if(b.jvp)run<T,D,Launch,decltype(src),false>(n,a,launch,src);else run<T,D,Launch,decltype(src),true>(n,a,launch,src);}
  else if(a.neighbors.wide){auto src=neighborhood::csr_view<int64_t>(a);if(b.jvp)run<T,D,Launch,decltype(src),false>(n,a,launch,src);else run<T,D,Launch,decltype(src),true>(n,a,launch,src);}
  else{auto src=neighborhood::csr_view<int32_t>(a);if(b.jvp)run<T,D,Launch,decltype(src),false>(n,a,launch,src);else run<T,D,Launch,decltype(src),true>(n,a,launch,src);}
 }
};
}
