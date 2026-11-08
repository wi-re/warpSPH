#pragma once
#include "native/csrc/grid.h"
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "execution/atomic.h"
#include "kernels/regularization.h"
#include "nt_pressure_sums_shape.h"
#include <type_traits>
namespace sph_native::frontend::pesph_sums {
constexpr int Fields=9,Slots=OUTPUT+Fields;
struct Buffers{Tensors fields,grid,bars,directions,gradients,outputs;double normalization,width;int radius,product;int64_t mask;bool deterministic;};
template<class T,int D,class Source,int Product>struct Row{
 RowArgs<T,D> a;Source source;T normalization;int64_t rows,mask;bool deterministic;
 const T *weights,*bars[5],*directions[Slots];T *gradients[Slots],*out[5];
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 SPH_HD void pair(int64_t i,int64_t j,T (&value)[5])const{
  constexpr bool Reverse=Product==1;using Trace=QuotientTrace<T,1024>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,Scalar<T,Reverse,1024>>;
  auto leaf=[&](T z,int k,int64_t at)->S{if constexpr(Product==0)return z;else return S::leaf(z,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  T raw[D];const T r=warp_compat::displacement(a,i,j,raw);S dx[D];
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];}
  S radius(r);if constexpr(Product!=0){const T epsilon=sizeof(T)==4?T(1e-7):T(1e-15),den=r>epsilon?r:epsilon;T partial[D];for(int d=0;d<D;++d)partial[d]=raw[d]/den;radius=primitive(r,dx,partial);}
  const S h=leaf(a.qh[i],QH,i),weight=leaf(weights[j],OUTPUT+4,j),mass=leaf(a.mass[j],MASS,j);
  auto kernel=[&](S H,bool derivative)->S{const S q=radius/H;if(q>S(1))return S(0);const S C(sph_native::normalization<T,D>(a.kernel)),k=shape_0<S,D>(q,a.kernel);if(!derivative)return k*C/integer_power(H,D);const S dk=shape_1<S,D>(q,a.kernel);const S norm=-C/integer_power(H,D+2);const S bracket=S(D)*H*k+radius*dk;return norm*bracket;};
  // Both public kernel arguments are h_i. Preserve each wrapper's arithmetic
  // and separate traces rather than cancelling symmetric averages.
  const S H=a.support==13?(h+h)/S(2):h;
  const S W=S(normalization)*((a.support==14||a.support==15)?(kernel(h,false)+kernel(h,false))/S(2):kernel(H,false));
  const S dW=S(normalization)*(a.support==15?(kernel(h,true)+kernel(h,true))/S(2):kernel(H,true));
  const S result[5]={S(0)+W,S(0)+weight*W,S(0)+dW,S(0)+weight*dW,S(0)+mass*W};
  if constexpr(Product==0)for(int k=0;k<5;++k)value[k]=result[k];
  else if constexpr(Product==1){for(int k=0;k<5;++k)result[k].seed(bars[k]?bars[k][i]:T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
  else for(int k=0;k<5;++k)value[k]=result[k].d;
 }
 SPH_HD void row(int64_t i)const{T sum[5]={};source.each(i,0,1,[&](neighborhood::Neighbor edge){T value[5]={};pair(i,edge.reference,value);if constexpr(Product!=1)for(int k=0;k<5;++k)sum[k]+=value[k];});if constexpr(Product!=1)for(int k=0;k<5;++k)out[k][i]=sum[k];}
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct Rows{
 const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.normalization=T(b.normalization);row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;row.weights=ptr<T>(b.fields[4]);
  for(int k=0;k<5;++k){row.bars[k]=ptr<T>(b.bars[k]);row.out[k]=Product!=1?b.outputs[k].mutable_data_ptr<T>():nullptr;}
  if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
