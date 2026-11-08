#pragma once
#include "nt_surface_cover.h"
namespace sph_native::frontend::surface {
constexpr int NearestSlots=OUTPUT+4;
struct NearestBuffers{Tensors fields,grid,directions,gradients,bars,outputs;double width;int radius,product;int64_t mask,row_start;bool deterministic;};
template<class T,int D,class Source,int Product>struct NearestRow{
 RowArgs<T,D> a;Source source;int64_t rows,mask,row_start;bool deterministic;
 const T *f[4],*bars[2],*directions[NearestSlots];T *gradients[NearestSlots],*outputs[2];
 SPH_HD void add(int k,int64_t at,T value)const{if(mask&(int64_t(1)<<k)){if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}}
 SPH_HD void row(int64_t i)const{
  const bool own=f[0][i]>T(.5);int64_t winner=-1;T best=T(1e30);
  if(!own&&query_allowed(a.qkind[i],a.direction))source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction)||f[1][j]<=T(.5))return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);if(r>=a.radius(i,j)&&i+row_start!=j)return;if(r<best){best=r;winner=j;}});
  const int slot=winner<0?OUTPUT+2:OUTPUT+3;const int64_t index=winner<0?i:winner;const T* normal=f[winner<0?2:3];
  if constexpr(Product==0){outputs[0][i]=own?T(0):best;for(int d=0;d<D;++d)outputs[1][i*D+d]=normal[index*D+d];return;}
  else if constexpr(Product==1){for(int d=0;d<D;++d)add(slot,index*D+d,bars[1]?bars[1][i*D+d]:T(0));}
  else{outputs[0][i]=T(0);for(int d=0;d<D;++d)outputs[1][i*D+d]=directions[slot]?directions[slot][index*D+d]:T(0);}
  if constexpr(Product==1){
   // Warp's integer-winner search still replays eligible candidates with zero
   // adjoints. Preserve NaN*0 geometry contamination from a losing candidate.
   if(!own&&query_allowed(a.qkind[i],a.direction))source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction)||f[1][j]<=T(.5))return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);if(r>=a.radius(i,j)&&i+row_start!=j)return;evaluate(i,j,T(0));});
  }
  if(winner>=0)evaluate(i,winner,bars[0]?bars[0][i]:T(0));
 }
 SPH_HD void evaluate(int64_t i,int64_t j,T seed)const{
  using Trace=CoverTrace<T>;using Storage=std::conditional_t<Product==1,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Product==1)trace=&storage;using S=pair_ad::Number<T,Product==1,64>;
  auto leaf=[&](T value,int k,int64_t at){return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  T raw[D];warp_compat::displacement(a,i,j,raw);S squared(0);for(int d=0;d<D;++d){S dx=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}dx.v=raw[d];squared+=dx*dx;}
  const S radius=pair_ad::sqrt(squared);
  if constexpr(Product==1){radius.seed(seed);trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
  else outputs[0][i]=radius.d;
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct NearestRows{const NearestBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  NearestRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;for(int k=0;k<4;++k)row.f[k]=ptr<T>(b.fields[k]);for(int k=0;k<2;++k){row.bars[k]=ptr<T>(b.bars[k]);row.outputs[k]=Product!=1?b.outputs[k].mutable_data_ptr<T>():nullptr;}
  if constexpr(Product!=0)for(int k=0;k<NearestSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
