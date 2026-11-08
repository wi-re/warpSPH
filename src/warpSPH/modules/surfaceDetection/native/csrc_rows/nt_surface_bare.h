#pragma once
#include "nt_surface_cover.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_sums_shape.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_force_gradient.h"
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPH_BARE_FN __noinline__
#else
#define SPH_BARE_FN
#endif
namespace sph_native::frontend::surface {
constexpr int BareSlots=OUTPUT+5;
struct BareBuffers{Tensors fields,grid,directions,gradients,bars,outputs;double normalization,threshold,width;int radius,product;int64_t mask,row_start;bool deterministic,same_positions;};
template<class T>struct BareTrace:pesph_sums::QuotientTrace<T,1024>{
 SPH_HD void reverse(){for(int n=this->count-1;n>=0;--n){const auto x=this->nodes[n];if(this->quotient[n]){if(x.a>=0)this->nodes[x.a].bar+=x.bar/x.da;if(x.b>=0)this->nodes[x.b].bar-=x.bar*x.db/x.da;}else{if(x.a>=0)this->nodes[x.a].bar+=warp_compat::rounded_scalar_term(x.da*x.bar);if(x.b>=0)this->nodes[x.b].bar+=warp_compat::rounded_scalar_term(x.db*x.bar);}}}
};
template<class Source,class Visit>SPH_HD void bare_groups(const Source& source,int64_t i,Visit visit){source.each(i,0,1,[&](neighborhood::Neighbor edge){visit(edge,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void bare_groups(const grid::Sources<T,D>& source,int64_t i,Visit visit){source.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product>struct BareRow{
 RowArgs<T,D> a;Source source;T normalization,threshold;int64_t rows,mask,row_start;bool deterministic,same_positions;const T *f[5],*bars[2],*directions[BareSlots];T *gradients[BareSlots],*outputs[2];
 SPH_HD void add(int k,int64_t at,T value)const{if(mask&(int64_t(1)<<k)){if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}}
 SPH_HD T distance(int64_t i,int64_t j,T (&dx)[D])const{warp_compat::displacement(a,i,j,dx);T rr(0);for(int d=0;d<D;++d)rr+=warp_compat::rounded_scalar_term(dx[d]*dx[d]);return std::sqrt(rr);}
 template<class S>SPH_HD S kernel(S radius,S hi,S hj)const{
  auto raw=[&](S h){S q=radius/h;if(q>S(1))return S(0);return pesph_sums::shape_0<S,D>(q,a.kernel)*S(sph_native::normalization<T,D>(a.kernel))/pesph_sums::integer_power(h,D);};
  if(a.support==14||a.support==15)return S(normalization)*((raw(hi)+raw(hj))/S(2));
  const S h=a.support==11?hi:a.support==12?hj:a.support==13?(hi+hj)/S(2):(hi>hj?hi:hj);return S(normalization)*raw(h);
 }
 SPH_HD T gate(int64_t i,int64_t j,T r,const T (&dx)[D])const{T w=kernel(r,a.qh[i],a.rh[j]);if(f[0]){T p(0);for(int d=0;d<D;++d)p+=f[1][i*D+d]*dx[d];w=f[0][i]*(T(1)+p)*w;}return w;}
 SPH_HD void unit(int64_t i,int64_t j,T (&value)[D])const{T x[D];const T r=distance(i,j,x),den=r+warp_compat::rounded_scalar_term(T(1e-14)*a.qh[i]);for(int d=0;d<D;++d)value[d]=x[d]/den;}
 template<bool Reverse>SPH_HD SPH_BARE_FN void pair(int64_t i,int64_t j,const T (&seed)[D],T (&tangent)[D])const{
  using Trace=BareTrace<T>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;using S=pesph_sums::Scalar<T,Reverse,1024>;
  auto leaf=[&](T z,int k,int64_t at){return S::leaf(z,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  T raw[D];const T r=distance(i,j,raw);S dx[D],squared(0);T r2(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}dx[d].v=raw[d];squared+=dx[d]*dx[d];r2+=warp_compat::rounded_scalar_term(raw[d]*raw[d]);}
  squared.v=r2;const S radius=pair_ad::sqrt(static_cast<typename S::Base>(squared));const S hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);S den=radius+S(T(1e-14))*hi;den.v=r+warp_compat::rounded_scalar_term(T(1e-14)*a.qh[i]);
  if constexpr(Reverse){
   // The reference computes an unused corrected gradient in BOTH passes.
   // Replay its zero adjoints rather than pruning its nonfinite products.
   const T epsilon=sizeof(T)==4?T(1e-7):T(1e-15),floor=r>epsilon?r:epsilon;T partial[D];for(int d=0;d<D;++d)partial[d]=raw[d]/floor;S kernel_radius=pesph_sums::primitive(r,dx,partial);
   S W=kernel(kernel_radius,hi,hj),G[D],corrected[D];
   auto gradient=[&](const S (&x)[D],S h,S (&g)[D]){T v[D],dg[D],H[D*D],gh[D];for(int d=0;d<D;++d)v[d]=x[d].v;pesph_force::raw_gradient<T,D>(v,r,h.v,a.kernel,dg,H,gh,true);S args[D+1];for(int d=0;d<D;++d)args[d]=x[d];args[D]=h;T jac[D+1];for(int d=0;d<D;++d){for(int e=0;e<D;++e)jac[e]=H[d*D+e];jac[D]=gh[d];g[d]=pesph_sums::primitive(dg[d],args,jac);}};
   if(a.support==14||a.support==15){S left[D],right[D],negative[D];gradient(dx,hi,left);for(int d=0;d<D;++d)negative[d]=-dx[d];if(a.support==15)gradient(negative,hj,right);else gradient(dx,hj,right);for(int d=0;d<D;++d)G[d]=S(normalization)*(a.support==15?(left[d]-right[d])/S(2):(left[d]+right[d])/S(2));}
   else{gradient(dx,a.support==11?hi:a.support==12?hj:a.support==13?(hi+hj)/S(2):(hi>hj?hi:hj),G);for(int d=0;d<D;++d)G[d]=S(normalization)*G[d];}
   auto field=[&](int k,int64_t at){return leaf(f[k][at],OUTPUT+k,at);};
   if(f[0]){const S A=field(0,i);S p(0);for(int d=0;d<D;++d)p+=field(1,i*D+d)*dx[d];p=S(1)+p;const S factor=A*W;
    for(int d=0;d<D;++d){S gB(0);for(int e=0;e<D;++e)gB+=field(3,i*D*D+d*D+e)*dx[e];corrected[d]=factor*field(1,i*D+d)+(A*p)*G[d]+(p*W)*field(2,i*D+d)+factor*gB;}W=A*p*W;
   }else for(int d=0;d<D;++d)corrected[d]=G[d];
   if(f[4])for(int d=0;d<D;++d){S unused(0);for(int e=0;e<D;++e)unused+=field(4,i*D*D+d*D+e)*corrected[e];}
   bool stable_self=same_positions&&i+row_start==j&&den.v!=T(0)&&std::isfinite(den.v);for(int d=0;d<D;++d)stable_self=stable_self&&std::isfinite(seed[d]);if(!stable_self){T dot(0);for(int d=0;d<D;++d){dot+=warp_compat::rounded_scalar_term(raw[d]*seed[d]);dx[d].seed(seed[d]/den.v);}den.seed(-dot/(den.v*den.v));}trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}
  }else for(int d=0;d<D;++d)tangent[d]=(dx[d].d-(raw[d]/den.v)*den.d)/den.v;
 }
 SPH_HD SPH_BARE_FN void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;T cover[D]{},partial[D]{},dcover[D]{},dpartial[D]{};int64_t group=-1;
  auto flush=[&](){for(int d=0;d<D;++d){cover[d]+=partial[d];partial[d]=T(0);if constexpr(Product==2){dcover[d]+=dpartial[d];dpartial[d]=T(0);}}};
  bare_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){flush();group=current;}const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T x[D];const T r=distance(i,j,x);if(!(gate(i,j,r,x)>T(0)))return;const T den=r+warp_compat::rounded_scalar_term(T(1e-14)*a.qh[i]);for(int d=0;d<D;++d)partial[d]+=x[d]/den;if constexpr(Product==2){T seed[D]{},du[D];pair<false>(i,j,seed,du);for(int d=0;d<D;++d)dpartial[d]+=du[d];}});flush();
  T square(0);for(int d=0;d<D;++d)square+=warp_compat::rounded_scalar_term(cover[d]*cover[d]);const T length=std::sqrt(square);T normal[D]{};if(length>T(0))for(int d=0;d<D;++d)normal[d]=cover[d]/length;
  if constexpr(Product==0){for(int d=0;d<D;++d)outputs[0][i*D+d]=normal[d];}
  if constexpr(Product==2){T dot(0);for(int d=0;d<D;++d)dot+=normal[d]*dcover[d];for(int d=0;d<D;++d)outputs[0][i*D+d]=length>T(0)?(dcover[d]-normal[d]*dot)/length:T(0);}
  T count(0),normal_bar[D]{};if constexpr(Product==1)for(int d=0;d<D;++d)normal_bar[d]=bars[0]?bars[0][i*D+d]:T(0);
  // Count is piecewise constant. Its dead arithmetic still participates in
  // the reference reverse, so preserve the zero-seeded second pass.
  source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T x[D];const T r=distance(i,j,x),den=r+warp_compat::rounded_scalar_term(T(1e-14)*a.qh[i]);const bool active=gate(i,j,r,x)>T(0);T seed[D]{};
   if(active){T dot(0),nn(0);for(int d=0;d<D;++d){dot-=(x[d]/den)*normal[d];nn+=normal[d]*normal[d];if constexpr(Product==1){normal_bar[d]-=(x[d]/den)*T(0);seed[d]=-normal[d]*T(0);}}if((std::acos(std::fmin(std::fmax(dot,T(-1)),T(1)))<=threshold/T(2)&&i+row_start!=j)||std::sqrt(nn)<=T(.5))count+=T(1);}
   if constexpr(Product==1){T unused[D];pair<true>(i,j,seed,unused);}
  });
  if constexpr(Product==0)outputs[1][i]=count;else if constexpr(Product==2)outputs[1][i]=T(0);
  else{T bar_cover[D]{};if(length>T(0)){const T inverse=T(1)/length;T dot(0);for(int d=0;d<D;++d)dot+=warp_compat::rounded_scalar_term(normal[d]*normal_bar[d]);for(int d=0;d<D;++d)bar_cover[d]=warp_compat::rounded_scalar_term(normal_bar[d]*inverse)-warp_compat::rounded_scalar_term(warp_compat::rounded_scalar_term(normal[d]*dot)*inverse);}
   source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T x[D],seed[D]{},unused[D];const T r=distance(i,j,x);if(gate(i,j,r,x)>T(0))for(int d=0;d<D;++d)seed[d]=bar_cover[d];pair<true>(i,j,seed,unused);});
  }
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct BareRows{const BareBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{BareRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.normalization=T(b.normalization);row.threshold=T(b.threshold);row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.same_positions=b.same_positions;for(int k=0;k<5;++k)row.f[k]=ptr<T>(b.fields[k]);for(int k=0;k<2;++k){row.bars[k]=ptr<T>(b.bars[k]);row.outputs[k]=Product!=1?b.outputs[k].mutable_data_ptr<T>():nullptr;}if constexpr(Product!=0)for(int k=0;k<BareSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);}
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
#undef SPH_BARE_FN
