#pragma once
#include "nt_inutsuka_pair.h"
#include "math/pair_ad.h"
#include "execution/atomic.h"
#include <type_traits>
namespace sph_native::frontend::godunov {
constexpr int InutsukaSlots=OUTPUT+FIELDS;
struct InutsukaBuffers{Buffers primal;Tensors bars,directions,gradients;int product;int64_t mask;bool deterministic;};
template<class T,int D,class Source,int Product>struct InutsukaRow{
 RowArgs<T,D> a;const T* f[FIELDS];Source source;Parameters p;int64_t row_start,rows,mask;bool deterministic;
 const T *bars[2],*directions[InutsukaSlots];T *gradients[InutsukaSlots],*out[2];
 SPH_HD void add(int k,int64_t at,T value)const{if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}
 SPH_HD void pair(int64_t i,int64_t j,T (&value)[D+1])const{
  constexpr bool Reverse=Product==1;using Trace=pair_ad::Trace<T,3072>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pair_ad::Number<T,Reverse,3072>>;
  auto leaf=[&](T z,int k,int64_t at)->S{if constexpr(Product==0)return z;else return S::leaf(z,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at)->S{return leaf(f[k][at],OUTPUT+k,at);};
  T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],r2(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];r2+=dx[d]*dx[d];}
  auto load=[&](int64_t at,bool ref){InutsukaParticle<S,D> q{};q.h=leaf(ref?a.rh[at]:a.qh[at],ref?sph_native::RH:sph_native::QH,at);q.mass=ref?leaf(a.mass[at],MASS,at):S(0);q.rho=field(ref?RRHO:QRHO,at);q.pressure=field(ref?RP:QP,at);q.gaussian_h=field(ref?RH:QH,at);
   for(int d=0;d<D;++d){q.velocity[d]=field(ref?RVEL:QVEL,at*D+d);q.grad_rho[d]=field(ref?RGRHO:QGRHO,at*D+d);if(!ref&&p.centred&&p.half_dt>0)q.acceleration[d]=field(QACC,at*D+d);}
   if(p.order>=2){for(int d=0;d<D*D;++d)q.jacobian[d]=field(ref?RJ:QJ,at*D*D+d);for(int d=0;d<2*D;++d)q.grad[d]=field(ref?RG:QG,at*2*D+d);}return q;};
  GsphPair<S,D> result{};if(!inutsuka_pair<S,D>(load(i,false),load(j,true),dx,r2,p,result))return;
  const S density=result.work;S gradient[D];for(int d=0;d<D;++d)gradient[d]=result.acceleration[d];
  for(int d=0;d<D+1;++d)value[d]=T(0);
  if constexpr(Product==0){for(int d=0;d<D;++d)value[d]=gradient[d];value[D]=density;}
  else if constexpr(Product==1){for(int d=0;d<D;++d)gradient[d].seed(bars[0]?bars[0][i*D+d]:T(0));density.seed(bars[1]?bars[1][i]:T(0));trace->reverse();
   for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}
  }else{for(int d=0;d<D;++d)value[d]=gradient[d].d;value[D]=density.d;}
 }
 SPH_HD void row(int64_t i)const{if(!query_allowed(a.qkind[i],a.direction))return;T sum[D+1]={};
  source.each(i,0,1,[&](neighborhood::Neighbor edge){if(edge.reference==i+row_start)return;if(!reference_allowed(a.rkind[edge.reference],a.direction))return;T value[D+1]={};pair(i,edge.reference,value);if constexpr(Product!=1)for(int d=0;d<D+1;++d)sum[d]+=value[d];});
  if constexpr(Product!=1){for(int d=0;d<D;++d)out[0][i*D+d]=sum[d];out[1][i]=sum[D];}
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct InutsukaRows{
 const InutsukaBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  InutsukaRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.p=b.primal.p;row.row_start=b.primal.row_start;row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);for(int k=0;k<2;++k){row.bars[k]=ptr<T>(b.bars[k]);row.out[k]=Product!=1?b.primal.outputs[k].mutable_data_ptr<T>():nullptr;}
  if constexpr(Product!=0)for(int k=0;k<InutsukaSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.primal.grid.empty())source(n,a,launch,grid::sources(a,b.primal.grid,b.primal.width,b.primal.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
