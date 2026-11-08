#pragma once
#include "nt_shock.h"
#include "native/csrc/grid.h"
#include "math/pair_ad.h"
#include "execution/atomic.h"
#include <type_traits>
namespace sph_native::frontend::shock {
constexpr int SignalSlots=OUTPUT+FIELDS;
struct SignalBuffers{Buffers primal;Tensors grid;double width;int radius;Tensors bars,directions,gradients;int64_t mask;int product;bool deterministic;};
template<class T,int D>SPH_HD T signal_value(const T (&dx)[D],const T (&velocity)[D],T radius,T h,T ci,T cj,int mode){
 T ux(0);for(int d=0;d<D;++d)ux+=velocity[d]*dx[d];const T mu=ux/(radius+T(1e-14)*h);if(mode==2)return ci+cj-T(3)*mu;return mu>T(0)?T(0):T(.5)*(ci+cj)-mu;
}
template<class Source,class Visit>SPH_HD void signal_groups(const Source& src,int64_t i,Visit visit){src.each(i,0,1,[&](neighborhood::Neighbor edge){visit(edge,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void signal_groups(const grid::Sources<T,D>& src,int64_t i,Visit visit){src.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product>struct SignalRow{
 RowArgs<T,D> a;const T* f[FIELDS];Source source;int mode;int64_t row_start,rows,mask;bool deterministic;
 const T *bar,*directions[SignalSlots];T *gradients[SignalSlots],*out;
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 SPH_HD void fallback(int64_t i)const{
  if(mode!=2)return;
  if constexpr(Product==0)out[i]=f[QCS][i];
  else if constexpr(Product==1){if(mask&(int64_t(1)<<(OUTPUT+QCS)))add(OUTPUT+QCS,i,bar?bar[i]:T(0));}
  else out[i]=directions[OUTPUT+QCS]?directions[OUTPUT+QCS][i]:T(0);
 }
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction)){fallback(i);return;}
  int64_t winner=-1,local=-1,group=-1;T best(0),local_best(0);
  auto finish_group=[&](){if(local>=0&&(winner<0||local_best>best)){winner=local;best=local_best;}local=-1;local_best=T(0);};
  signal_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){
   if(mode==2&&current!=group){finish_group();group=current;}
   const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T dx[D],velocity[D];const T r=warp_compat::displacement(a,i,j,dx);if(r>=a.radius(i,j)&&i+row_start!=j)return;
   for(int d=0;d<D;++d)velocity[d]=f[QVEL][i*D+d]-f[RVEL][j*D+d];const T value=signal_value(dx,velocity,r,a.qh[i],f[QCS]?f[QCS][i]:T(1),f[RCS]?f[RCS][j]:T(1),mode);
   if(mode==2){if(local<0||value>local_best){local=j;local_best=value;}}
   else if(value>best){winner=j;best=value;}
  });
  if(mode==2)finish_group();
  if constexpr(Product==0){if(winner<0)fallback(i);else out[i]=best;return;}
  if constexpr(Product==1){
   // Warp replays zero adjoints of eligible argmax candidates. Its reverse
   // continue skips support-rejected candidates, including their geometry.
   source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);if(!(r>=a.radius(i,j)&&i+row_start!=j))evaluate(i,j,T(0));});
  }
  if(winner>=0)evaluate(i,winner,bar?bar[i]:T(0));else fallback(i);
 }
 SPH_HD void evaluate(int64_t i,int64_t j,T seed)const{
  using Trace=pair_ad::Trace<T,192>;using Storage=std::conditional_t<Product==1,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Product==1)trace=&storage;
  using S=pair_ad::Number<T,Product==1,192>;
  auto leaf=[&](T value,int k,int64_t at){return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at){return f[k]?leaf(f[k][at],OUTPUT+k,at):S(1);};
  T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],velocity[D],squared(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}dx[d].v=raw[d];squared+=dx[d]*dx[d];}
  const S radius=pair_ad::sqrt(squared);S value(0);
  {for(int d=0;d<D;++d)velocity[d]=field(QVEL,i*D+d)-field(RVEL,j*D+d);value=signal_value(dx,velocity,radius,leaf(a.qh[i],QH,i),field(QCS,i),field(RCS,j),mode);}
  if constexpr(Product==1){value.seed(seed);trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
  else out[i]=value.d;
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct SignalRows{
 const SignalBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  SignalRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.mode=b.primal.mode;row.row_start=b.primal.row_start;row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;row.bar=b.bars.empty()?nullptr:ptr<T>(b.bars[0]);row.out=Product!=1?b.primal.output.mutable_data_ptr<T>():nullptr;
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);if constexpr(Product!=0)for(int k=0;k<SignalSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{
  switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}
 }
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{
  if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));
 }
};
}
