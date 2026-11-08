#pragma once
#include "native/csrc/grid.h"
#include "kernels/regularization.h"
#include "util/directionality.h"
#include "execution/atomic.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_sums_shape.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_force_gradient.h"
#include <type_traits>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPH_RAW_SHIFT_FN __noinline__
#else
#define SPH_RAW_SHIFT_FN
#endif
namespace sph_native::frontend::raw_shift {
constexpr int Fields=6,Slots=OUTPUT+Fields;
struct Buffers{Tensors fields,grid,directions,gradients;Tensor bar,out;double R,W0,normalization,width;int exponent,radius,product;int64_t mask,row_start;bool deterministic;};
template<class T>struct Trace:pesph_sums::QuotientTrace<T,1024>{
 SPH_HD void reverse(){for(int n=this->count-1;n>=0;--n){const auto x=this->nodes[n];if(this->quotient[n]){if(x.a>=0)this->nodes[x.a].bar+=x.bar/x.da;if(x.b>=0)this->nodes[x.b].bar-=x.bar*x.db/x.da;}else{if(x.a>=0)this->nodes[x.a].bar+=warp_compat::rounded_scalar_term(x.da*x.bar);if(x.b>=0)this->nodes[x.b].bar+=warp_compat::rounded_scalar_term(x.db*x.bar);}}}
};
template<class Source,class Visit>SPH_HD void groups(const Source& src,int64_t i,Visit visit){src.each(i,0,1,[&](neighborhood::Neighbor e){visit(e,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void groups(const grid::Sources<T,D>& src,int64_t i,Visit visit){src.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product>struct Row{
 RowArgs<T,D> a;Source source;const T* f[Fields];const T* directions[Slots];T* gradients[Slots];const T* bar;T* out;T R,W0,normalization;int exponent;int64_t rows,mask,row_start;bool deterministic;
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 template<class S>SPH_HD S kernel(S radius,S hi,S hj)const{
  auto raw=[&](S h){const S q=radius/h;if(q>S(1))return S(0);return pesph_sums::shape_0<S,D>(q,a.kernel)*S(sph_native::normalization<T,D>(a.kernel))/pesph_sums::integer_power(h,D);};
  if(a.support==14||a.support==15)return S(normalization)*((raw(hi)+raw(hj))/S(2));return S(normalization)*raw(pairwise_support(hi,hj,a.support));
 }
 SPH_HD SPH_RAW_SHIFT_FN void pair(int64_t i,int64_t j,const T (&raw)[D],T r,T (&output)[D])const{
  constexpr bool Reverse=Product==1;using Tape=Trace<T>;using Storage=std::conditional_t<Reverse,Tape,char>;Storage storage;Tape* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pesph_sums::Scalar<T,Reverse,1024>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at){return leaf(f[k][at],OUTPUT+k,at);};
  S dx[D];for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];}
  S radius(r);if constexpr(Product!=0){const T eps=sizeof(T)==4?T(1e-7):T(1e-15),den=r>eps?r:eps;T partial[D];for(int d=0;d<D;++d)partial[d]=raw[d]/den;radius=pesph_sums::primitive(r,dx,partial);}
  const S hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  auto gradient=[&](const S (&x)[D],S h,S (&g)[D]){T v[D],dg[D],H[D*D],gh[D];for(int d=0;d<D;++d){if constexpr(Product==0)v[d]=x[d];else v[d]=x[d].v;}T width;if constexpr(Product==0)width=h;else width=h.v;pesph_force::raw_gradient<T,D>(v,r,width,a.kernel,dg,H,gh,Product!=0);
   if constexpr(Product==0)for(int d=0;d<D;++d)g[d]=dg[d];else{S args[D+1];for(int d=0;d<D;++d)args[d]=x[d];args[D]=h;for(int d=0;d<D;++d){T partial[D+1];for(int e=0;e<D;++e)partial[e]=H[d*D+e];partial[D]=gh[d];g[d]=pesph_sums::primitive(dg[d],args,partial);}}};
  S W=kernel(radius,hi,hj),G[D];
  if(a.support==14||a.support==15){S left[D],right[D],negative[D];gradient(dx,hi,left);for(int d=0;d<D;++d)negative[d]=-dx[d];if(a.support==15)gradient(negative,hj,right);else gradient(dx,hj,right);for(int d=0;d<D;++d)G[d]=S(normalization)*(a.support==15?(left[d]-right[d])/S(2):(left[d]+right[d])/S(2));}
  else{gradient(dx,pairwise_support(hi,hj,a.support),G);for(int d=0;d<D;++d)G[d]*=S(normalization);}
  if(f[2]){
   // The value and gradient wrappers independently evaluate W in Warp.
   const S A=field(2,i);S p(0);for(int d=0;d<D;++d)p+=field(3,i*D+d)*dx[d];p=S(1)+p;const S gradient_W=kernel(radius,hi,hj),factor=A*gradient_W;
   for(int d=0;d<D;++d){S gB(0);for(int e=0;e<D;++e)gB+=field(5,i*D*D+d*D+e)*dx[e];G[d]=factor*field(3,i*D+d)+(A*p)*G[d]+(p*gradient_W)*field(4,i*D+d)+factor*gB;}W=A*p*W;
  }
  using std::pow;const S k=W/S(W0),weight=S(.5)*leaf(a.mass[j],MASS,j)/(field(0,i)+field(1,j)),scale=weight*(S(1)+S(R)*pow(k,S(exponent)));S value[D];for(int d=0;d<D;++d)value[d]=S(0)+scale*G[d];
  if constexpr(Product==0)for(int d=0;d<D;++d)output[d]=value[d];
  else if constexpr(Reverse){for(int d=0;d<D;++d)value[d].seed(bar?bar[i*D+d]:T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
  else for(int d=0;d<D;++d)output[d]=value[d].d;
 }
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;T total[D]{},local[D]{};int64_t group=-1;auto flush=[&](){for(int d=0;d<D;++d){total[d]+=local[d];local[d]=T(0);}};
  groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){flush();group=current;}const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction)||i+row_start==j)return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);if(r>a.radius(i,j))return;T value[D]{};pair(i,j,dx,r,value);if constexpr(Product!=1)for(int d=0;d<D;++d)local[d]+=value[d];});
  if constexpr(Product!=1){flush();for(int d=0;d<D;++d)out[i*D+d]=total[d];}
 }
 SPH_HD void operator()(int64_t i)const{if constexpr(Product==1){if(deterministic){for(int64_t q=0;q<rows;++q)row(q);return;}}row(i);}
};
struct Rows{const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;row.R=T(b.R);row.W0=T(b.W0);row.normalization=T(b.normalization);row.exponent=b.exponent;for(int k=0;k<Fields;++k)row.f[k]=ptr<T>(b.fields[k]);if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);}
 template<class T,int D,class Launch,class Source>void product(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,source);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,source);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,source);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())product(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)product(n,a,launch,neighborhood::csr_view<int64_t>(a));else product(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
#undef SPH_RAW_SHIFT_FN
