#pragma once
#include "native/csrc/grid.h"
#include "kernels/regularization.h"
#include "util/directionality.h"
#include "math/explicit_ad.h"
#include "execution/atomic.h"
#include <type_traits>
namespace sph_native::frontend::shift_velocity {
constexpr int Slots=OUTPUT+2;
struct Buffers{Tensors fields,grid,directions,gradients;Tensor bar,out;double width;int radius,product;int64_t mask,row_start;bool deterministic;};
template<class T,int D,class Source,int Product>struct Row{
 RowArgs<T,D> a;Source source;const T* f[2];const T* directions[Slots];T* gradients[Slots];const T* bar;T* out;int64_t rows,mask,row_start;bool deterministic;
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 SPH_HD void evaluate(int64_t i,int64_t j,T seed)const{
  using Trace=explicit_ad::Trace<T,128>;using Storage=std::conditional_t<Product==1,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Product==1)trace=&storage;
  using S=pair_ad::Number<T,Product==1,128>;
  auto leaf=[&](T value,int k,int64_t at){return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],squared(0),dot(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}dx[d].v=raw[d];squared+=dx[d]*dx[d];}
  for(int d=0;d<D;++d)dot+=(leaf(f[1][j*D+d],OUTPUT+1,j*D+d)-leaf(f[0][i*D+d],OUTPUT,i*D+d))*dx[d];
  const S radius=pair_ad::sqrt(squared);const S value=pair_ad::abs(explicit_ad::divide(dot,radius+S(T(1e-14))*leaf(a.qh[i],QH,i)));
  if constexpr(Product==1){value.seed(seed);trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
  else out[i]=value.d;
 }
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;
  int64_t winner=-1;T best(0);
  source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction)||i+row_start==j)return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);if(r>=a.radius(i,j))return;
   T dot(0);for(int d=0;d<D;++d)dot+=(f[1][j*D+d]-f[0][i*D+d])*dx[d];const T value=std::abs(dot/(r+T(1e-14)*a.qh[i]));if(value>best){winner=j;best=value;}
  });
  if constexpr(Product==0){out[i]=best;return;}
  if constexpr(Product==1){
   // Warp replays admitted argmax arithmetic with zero bars. A reverse continue
   // skips rejected support/self/kind candidates, including their geometry.
   source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction)||i+row_start==j)return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);if(!(r>=a.radius(i,j)))evaluate(i,j,T(0));});
  }
  if(winner>=0)evaluate(i,winner,bar?bar[i]:T(0));
 }
 SPH_HD void operator()(int64_t i)const{if constexpr(Product==1){if(deterministic){for(int64_t q=0;q<rows;++q)row(q);return;}}row(i);}
};
struct Rows{const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;
  for(int k=0;k<2;++k)row.f[k]=ptr<T>(b.fields[k]);if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void product(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,source);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,source);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,source);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())product(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)product(n,a,launch,neighborhood::csr_view<int64_t>(a));else product(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
