#pragma once
#include "nt_surface.h"
#include "native/csrc/grid.h"
#include "math/pair_ad.h"
#include "kernels/gradient_shape.h"
#include "execution/atomic.h"
#include <type_traits>
namespace sph_native::frontend::surface {
// CPU Warp rounds each adjoint product before adding to a shared vector slot.
template<class T>struct CoverTrace:pair_ad::Trace<T,64>{
 SPH_HD void reverse(){for(int n=this->count-1;n>=0;--n){const auto x=this->nodes[n];if(x.a>=0)this->nodes[x.a].bar+=warp_compat::rounded_scalar_term(x.da*x.bar);if(x.b>=0)this->nodes[x.b].bar+=warp_compat::rounded_scalar_term(x.db*x.bar);}}
};
struct CoverBuffers{Tensors grid,directions,gradients;Tensor bar,out;double width;int radius,product;int64_t mask,row_start;bool deterministic;};
template<class T,int D,class Source,int Product>struct CoverRow{
 RowArgs<T,D> a;Source source;int64_t rows,mask,row_start;bool deterministic;const T* bar;const T* directions[OUTPUT];T* gradients[OUTPUT];T* out;
 SPH_HD void add(int k,int64_t at,T value)const{if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;
  source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction)||i+row_start==j)return;
   T raw[D];const T r=warp_compat::displacement(a,i,j,raw);if(r>a.radius(i,j))return;const T den=r>T(1e-30)?r:T(1e-30);
   if constexpr(Product==0){for(int d=0;d<D;++d)out[i*D+d]+=raw[d]/den;return;}
   else{
    using Trace=CoverTrace<T>;using Storage=std::conditional_t<Product==1,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Product==1)trace=&storage;using S=pair_ad::Number<T,Product==1,64>;
    auto leaf=[&](T value,int k,int64_t at){return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
    S dx[D],squared(0);for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}dx[d].v=raw[d];squared+=dx[d]*dx[d];}
    S radius=pair_ad::sqrt(squared);
    if constexpr(Product==1){
     // Warp vector/scalar adj_div groups the scalar pullback as dot(a,bar)/s^2.
     T dot(0);for(int d=0;d<D;++d){const T seed=bar?bar[i*D+d]:T(0);dot+=raw[d]*seed;dx[d].seed(seed/den);}if(r>T(1e-30))radius.seed(-dot/(den*den));trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}
    }else{
     // Native classic-forward extension uses the stable selected-map Jacobian.
     // Avoid squaring the 1e-30 floor (which underflows in FP32).
     T dr(0);if(r>T(1e-30))for(int d=0;d<D;++d)dr+=(raw[d]/r)*dx[d].d;
     for(int d=0;d<D;++d)out[i*D+d]+=(dx[d].d-(r>T(1e-30)?(raw[d]/r)*dr:T(0)))/den;
    }
   }
  });
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct CoverRows{const CoverBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  CoverRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;
  if constexpr(Product!=0)for(int k=0;k<OUTPUT;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
