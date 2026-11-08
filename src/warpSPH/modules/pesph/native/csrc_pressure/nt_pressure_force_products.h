#pragma once
#include "native/csrc/grid.h"
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "execution/atomic.h"
#include "kernels/regularization.h"
#include "nt_pressure_force_gradient.h"
#include <type_traits>
namespace sph_native::frontend::pesph_force {
constexpr int Fields=9,Slots=OUTPUT+Fields;
struct Buffers{Tensors fields,grid,bars,directions,gradients,outputs;double normalization,width;int radius,product;int64_t row_start,mask;bool deterministic;};
template<class T,int D,class Source,int Product>struct Row{
 RowArgs<T,D> a;Source source;T normalization;int64_t row_start,rows,mask;bool deterministic;
 const T *f[Fields],*bars[2],*directions[Slots];T *gradients[Slots],*out[2];
 SPH_HD void add(int k,int64_t at,T z)const{if(!(mask&(int64_t(1)<<k)))return;if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 SPH_HD T tangent(int k,int64_t at)const{return directions[k]?directions[k][at]:T(0);}
 SPH_HD void pair(int64_t i,int64_t j,T (&value)[D+1])const{
  T x[D],gi[D],gj[D];const T r=warp_compat::displacement(a,i,j,x);gradient_value<T,D>(x,r,a.qh[i],a.kernel,a.support,normalization,gi);gradient_value<T,D>(x,r,a.rh[j],a.kernel,a.support,normalization,gj);
  constexpr bool Reverse=Product==1;using Trace=pesph_sums::QuotientTrace<T,64>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pesph_sums::Scalar<T,Reverse,64>>;
  auto leaf=[&](T z,int k,int64_t at)->S{if constexpr(Product==0)return z;else return S::leaf(z,tangent(k,at),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at){return leaf(f[k][at],OUTPUT+k,at);};
  const S mass=field(0,i),qw=field(3,i),rw=field(4,j),qfactor=field(5,i),rfactor=field(6,j),qgrad=field(7,i),rgrad=field(8,j);
  const S left=(qw*qfactor/mass)*(rw-qgrad),right=(rw*rfactor/mass)*(qw-rgrad);
  if constexpr(Product==1){
   const T bw=bars[1]?bars[1][i]:T(0),dot_bar=left.v*bw;T dot(0),left_bar(0),right_bar(0),bgi[D],bgj[D],ba[D];
   for(int d=0;d<D;++d){const T velocity=f[1][i*D+d]-f[2][j*D+d];dot+=velocity*gi[d];ba[d]=-(bars[0]?bars[0][i*D+d]:T(0));bgi[d]=velocity*dot_bar;bgj[d]=right.v*ba[d];add(OUTPUT+1,i*D+d,gi[d]*dot_bar);add(OUTPUT+2,j*D+d,-gi[d]*dot_bar);}
   left_bar=dot*bw;T acc_left(0);for(int d=0;d<D;++d){acc_left+=gi[d]*ba[d];right_bar+=gj[d]*ba[d];bgi[d]+=left.v*ba[d];}left_bar+=acc_left;
   left.seed(left_bar);right.seed(right_bar);trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}
   auto scatter=[&](int d,T z){add(QX,i*D+d,z);add(RX,j*D+d,-z);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-x[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0)){add(LO,d,winding*z);add(HI,d,-winding*z);}}};
   add(RH,j,gradient_reverse<T,D>(x,r,a.rh[j],bgj,a.kernel,a.support,normalization,scatter));add(QH,i,gradient_reverse<T,D>(x,r,a.qh[i],bgi,a.kernel,a.support,normalization,scatter));
  }else if constexpr(Product==0){T dot(0);for(int d=0;d<D;++d){value[d]=T(0)-(left*gi[d]+right*gj[d]);dot+=(f[1][i*D+d]-f[2][j*D+d])*gi[d];}value[D]=T(0)+left*dot;}
  else{
   T direction[D],dgi[D],dgj[D];for(int d=0;d<D;++d){direction[d]=tangent(QX,i*D+d)-tangent(RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-x[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))direction[d]+=winding*(tangent(LO,d)-tangent(HI,d));}}
   gradient_tangent<T,D>(x,r,a.qh[i],direction,tangent(QH,i),a.kernel,a.support,normalization,dgi);gradient_tangent<T,D>(x,r,a.rh[j],direction,tangent(RH,j),a.kernel,a.support,normalization,dgj);
   const bool geometry=directions[QX]||directions[RX]||directions[QH]||directions[RH]||directions[LO]||directions[HI];S dot(0);
   for(int d=0;d<D;++d){const S g=S::leaf(gi[d],dgi[d],nullptr,0,0,geometry),h=S::leaf(gj[d],dgj[d],nullptr,0,0,geometry),velocity=field(1,i*D+d)-field(2,j*D+d);const S acceleration=S(0)-(left*g+right*h);value[d]=acceleration.d;dot+=velocity*g;}value[D]=(S(0)+left*dot).d;
  }
 }
 SPH_HD void row(int64_t i)const{T sum[D+1]={};source.each(i,0,1,[&](neighborhood::Neighbor edge){if(edge.reference==i+row_start)return;T value[D+1]={};pair(i,edge.reference,value);if constexpr(Product!=1)for(int k=0;k<D+1;++k)sum[k]+=value[k];});if constexpr(Product!=1){for(int d=0;d<D;++d)out[0][i*D+d]=sum[d];out[1][i]=sum[D];}}
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct Rows{
 const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.normalization=T(b.normalization);row.mask=b.mask;row.row_start=b.row_start;row.rows=n;row.deterministic=b.deterministic;
  for(int k=0;k<Fields;++k)row.f[k]=ptr<T>(b.fields[k]);for(int k=0;k<2;++k){row.bars[k]=ptr<T>(b.bars[k]);row.out[k]=Product!=1?b.outputs[k].mutable_data_ptr<T>():nullptr;}
  if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
