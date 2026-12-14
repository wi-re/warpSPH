#pragma once
#include "native/csrc/grid.h"
#include "kernels/regularization.h"
#include "util/directionality.h"
#include "execution/atomic.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_sums_shape.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_force_gradient.h"
#include <type_traits>
#include <cmath>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPH_SURFACE_PRESSURE_FN __noinline__
#elif defined(__GNUC__) || defined(__clang__)
// Preserve existing pair materialization/scheduling; this change is confined
// to the row reduction. CPU inlining is a separate performance choice.
#define SPH_SURFACE_PRESSURE_FN __attribute__((noinline))
#else
#define SPH_SURFACE_PRESSURE_FN
#endif
namespace sph_native::frontend::surface_pressure {
// Ordinary FP32 addition tree within contiguous blocks of eight. The partials
// represent disjoint terms, never high/low components or compensation residuals.
// Completed blocks and spatial groups retain their original traversal order.
struct PressureFloatSum {
 float one=0.f,two=0.f,four=0.f,blocks=0.f;unsigned count=0;
 SPH_HD void add(float x){const unsigned n=++count;
  if(n&1u){one=x;return;}x=one+x;
  if(n&2u){two=x;return;}x=two+x;
  if(n&4u){four=x;return;}blocks+=four+x;
 }
 SPH_HD float result()const{float tail=0.f;if(count&1u)tail=one;if(count&2u)tail=two+tail;if(count&4u)tail=four+tail;return blocks+tail;}
 SPH_HD void add(PressureFloatSum b){add(b.result());}
 SPH_HD bool finite()const{return std::isfinite(result());}
};
constexpr int Fields=10,Slots=OUTPUT+Fields;
struct Buffers{Tensors fields,grid,directions,gradients;Tensor bar,out;double normalization,width;int scheme,radius,product;Tensor surface_mask;int64_t mask,row_start;bool deterministic;};
template<class T,int D>struct Trace:pesph_sums::QuotientTrace<T,1024>{
 struct Gradient{int end,input[D+1],output[D];T jac[(D+1)*D];};Gradient gradients[2];int gradient_count=0;
 SPH_HD void reverse(){for(int n=this->count-1;n>=0;--n){
  int block=-1;for(int k=0;k<gradient_count;++k)if(gradients[k].end==n)block=k;
  if(block>=0){
   // Warp's custom gradient pullback materializes one matrix-vector product
   // and one scalar dot, rather than scattering each output separately.
   const auto& g=gradients[block];for(int k=0;k<D+1;++k)if(g.input[k]>=0){T sum(0);for(int d=0;d<D;++d)sum+=warp_compat::rounded_scalar_term(g.jac[k*D+d]*this->nodes[g.output[d]].bar);this->nodes[g.input[k]].bar+=sum;}
  }else{const auto x=this->nodes[n];if(this->quotient[n]){if(x.a>=0)this->nodes[x.a].bar+=x.bar/x.da;if(x.b>=0)this->nodes[x.b].bar-=x.bar*x.db/x.da;}else{if(x.a>=0)this->nodes[x.a].bar+=warp_compat::rounded_scalar_term(x.da*x.bar);if(x.b>=0)this->nodes[x.b].bar+=warp_compat::rounded_scalar_term(x.db*x.bar);}}
 }}
};
template<class Source,class Visit>SPH_HD void groups(const Source& src,int64_t i,Visit visit){src.each(i,0,1,[&](neighborhood::Neighbor e){visit(e,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void groups(const grid::Sources<T,D>& src,int64_t i,Visit visit){src.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product>struct Row{
 RowArgs<T,D> a;Source source;const T* f[Fields];const T* directions[Slots];T* gradients[Slots];const T* bar;T* out;T normalization;int scheme;const int32_t* surface_mask;bool broadcast_q,broadcast_r;int64_t rows,mask,row_start;bool deterministic;
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 template<class S>SPH_HD S shape(S q)const{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return pesph_sums::shape_0<S,D>(q,a.kernel);
#else
  if(a.kernel!=41)return pesph_sums::shape_0<S,D>(q,a.kernel);
  const S left=pesph_sums::integer_power(S(1)-q,3),right=pesph_sums::integer_power(q,3);
  if(q<S(.5)){
   S product=(S(2)*left)*right;
   // A shared out-of-line shape template can come from another translation
   // unit. Materialize this sampling-owned value before cohesion's subtract.
   if constexpr(std::is_floating_point_v<S>){volatile S rounded=product;product=rounded;}
   else product.v=warp_compat::rounded_scalar_term(product.v);
   return product-S(1)/S(64);
  }
  return left*right;
#endif
 }
 template<class S>SPH_HD S kernel(S radius,S hi,S hj)const{
  auto raw=[&](S h){const S q=radius/h;if(q>S(1))return S(0);return shape(q)*S(sph_native::normalization<T,D>(a.kernel))/pesph_sums::integer_power(h,D);};
  if(a.support==14||a.support==15)return S(normalization)*((raw(hi)+raw(hj))/S(2));return S(normalization)*raw(pairwise_support(hi,hj,a.support));
 }
 template<class S,bool Reverse>SPH_HD void gradient(const S (&x)[D],S h,T r,Trace<T,D>* trace,S (&g)[D])const{
  T v[D],dg[D],H[D*D],gh[D];
  for(int d=0;d<D;++d){if constexpr(Product==0){v[d]=x[d];}else{v[d]=x[d].v;}}
  T width;if constexpr(Product==0){width=h;}else{width=h.v;}
  pesph_force::raw_gradient<T,D>(v,r,width,a.kernel,dg,H,gh,Product!=0);
  if constexpr(Product==0){for(int d=0;d<D;++d)g[d]=dg[d];}
  else{
   S args[D+1];for(int d=0;d<D;++d)args[d]=x[d];args[D]=h;
   if constexpr(Reverse){
    bool active=false;for(int k=0;k<D+1;++k)active=active||args[k].node>=0;
    if(active){
     assert(trace->gradient_count<2);
     auto& block=trace->gradients[trace->gradient_count++];
     for(int k=0;k<D+1;++k){block.input[k]=args[k].node;for(int d=0;d<D;++d)block.jac[k*D+d]=k==D?gh[d]:H[k*D+d];}
     for(int d=0;d<D;++d){g[d]=S(dg[d]);g[d].trace=trace;g[d].node=trace->record(-1,-1,T(0),T(0));block.output[d]=g[d].node;}
     block.end=g[D-1].node;
    }else{for(int d=0;d<D;++d)g[d]=S(dg[d]);}
   }else{
    for(int d=0;d<D;++d){T partial[D+1];for(int e=0;e<D;++e)partial[e]=H[d*D+e];partial[D]=gh[d];g[d]=pesph_sums::primitive(dg[d],args,partial);}
   }
  }
 }
 SPH_HD SPH_SURFACE_PRESSURE_FN void pair(int64_t i,int64_t j,const T (&raw)[D],T r,T (&output)[D],T (&tangent)[D],bool& active,bool scatter=true)const{
  constexpr bool Reverse=Product==1;using Tape=Trace<T,D>;using Storage=std::conditional_t<Reverse,Tape,char>;Storage storage;Tape* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pesph_sums::Scalar<T,Reverse,1024>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at){return leaf(f[k][at],OUTPUT+k,at);};
  S dx[D];for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];}
  S radius(r);if constexpr(Product!=0){if(f[2]){const T eps=sizeof(T)==4?T(1e-7):T(1e-15),den=r>eps?r:eps;T partial[D];for(int d=0;d<D;++d)partial[d]=raw[d]/den;radius=pesph_sums::primitive(r,dx,partial);}}
  const S hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  const S mass=leaf(a.mass[j],MASS,j),rhoj=field(1,j);const S apparent=f[7]?field(7,j):mass/rhoj;
  S G[D];
  if(a.support==14||a.support==15){S left[D],right[D],negative[D];gradient<S,Reverse>(dx,hi,r,trace,left);for(int d=0;d<D;++d)negative[d]=-dx[d];if(a.support==15)gradient<S,Reverse>(negative,hj,r,trace,right);else gradient<S,Reverse>(dx,hj,r,trace,right);for(int d=0;d<D;++d)G[d]=S(normalization)*(a.support==15?(left[d]-right[d])/S(2):(left[d]+right[d])/S(2));}
  else{gradient<S,Reverse>(dx,pairwise_support(hi,hj,a.support),r,trace,G);for(int d=0;d<D;++d)G[d]*=S(normalization);}
  if(f[2]){
   // The value and gradient wrappers independently evaluate W in Warp.
   const S A=field(2,i);S p(0);for(int d=0;d<D;++d)p+=field(3,i*D+d)*dx[d];p=S(1)+p;const S gradient_W=kernel(radius,hi,hj),factor=A*gradient_W;
   for(int d=0;d<D;++d){S gB(0);for(int e=0;e<D;++e)gB+=field(5,i*D*D+d*D+e)*dx[e];G[d]=factor*field(3,i*D+d)+(A*p)*G[d]+(p*gradient_W)*field(4,i*D+d)+factor*gB;}
  }
  if(f[6]){S transformed[D];for(int d=0;d<D;++d){transformed[d]=S(0);for(int e=0;e<D;++e)transformed[d]+=field(6,i*D*D+d*D+e)*G[e];}for(int d=0;d<D;++d)G[d]=transformed[d];}
  const S Pi=field(8,broadcast_q?0:i),Pj=field(9,broadcast_r?0:j),rhoi=field(0,i);S pressure(0);
  switch(scheme){case 0:pressure=Pj-Pi;break;case 1:pressure=Pj+Pi;break;case 2:pressure=(Pi>=S(0)||(surface_mask&&surface_mask[i]==1))?Pj+Pi:Pj-Pi;break;case 3:pressure=Pi;break;case 4:pressure=Pj;break;case 5:pressure=(Pj/(rhoj*rhoj)+Pi/(rhoi*rhoi))*(rhoi*rhoj);break;}
  const S scale=apparent*pressure;S value[D];for(int d=0;d<D;++d)value[d]=scale*G[d];
  if constexpr(Product==0){for(int d=0;d<D;++d)output[d]=value[d];}
  else{
   for(int d=0;d<D;++d)output[d]=value[d].v;
   if constexpr(Reverse){if(scatter){for(int d=0;d<D;++d)value[d].seed(-(bar?bar[i*D+d]:T(0))/f[0][i]);trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}}
   else for(int d=0;d<D;++d){tangent[d]=value[d].d;active=active||value[d].node>=0;}
  }
 }

 template<class Sum>SPH_HD void finish(int64_t i,const Sum (&total)[D],const Sum (&dtotal)[D],bool active)const{
  if constexpr(Product==0){for(int d=0;d<D;++d)out[i*D+d]=-T(total[d])/f[0][i];}
  else if constexpr(Product==1){
   // Warp's vector/scalar quotient contracts its density pullback once.
   T dot(0);for(int d=0;d<D;++d)dot+=warp_compat::rounded_scalar_term((-T(total[d]))*(bar?bar[i*D+d]:T(0)));
   if(mask&(int64_t(1)<<OUTPUT))add(OUTPUT,i,-dot/(f[0][i]*f[0][i]));
  }else{
   using S=pesph_sums::Scalar<T,false,1024>;
   const S rho=S::leaf(f[0][i],directions[OUTPUT]?directions[OUTPUT][i]:T(0),nullptr,0,0,bool(directions[OUTPUT])),inverse=S(1)/rho;
   for(int d=0;d<D;++d){const S numerator=S::leaf(-T(total[d]),-T(dtotal[d]),nullptr,0,0,active);out[i*D+d]=(numerator*inverse).d;}
  }
 }
 SPH_HD void row(int64_t i)const{
  bool reverse_done=false;
  if constexpr(std::is_same_v<T,float>&&D==2){
   PressureFloatSum total[D],local[D],dtotal[D],dlocal[D];int64_t group=-1;bool active=false;
   auto flush=[&](){for(int d=0;d<D;++d){total[d].add(local[d]);local[d]=PressureFloatSum{};if constexpr(Product==2){dtotal[d].add(dlocal[d]);dlocal[d]=PressureFloatSum{};}}};
   if(query_allowed(a.qkind[i],a.direction))groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){flush();group=current;}const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);T value[D]{},tangent[D]{};pair(i,j,dx,r,value,tangent,active);for(int d=0;d<D;++d){local[d].add(value[d]);if constexpr(Product==2)dlocal[d].add(tangent[d]);}});flush();
   float values[D],directions[D]{};bool finite=true;
   for(int d=0;d<D;++d){values[d]=total[d].result();finite=finite&&total[d].finite()&&std::isfinite(values[d]);if constexpr(Product==2){directions[d]=dtotal[d].result();finite=finite&&dtotal[d].finite()&&std::isfinite(directions[d]);}}
   if(finite){finish(i,values,directions,active);return;}
   // Reverse pair gradients were already scattered. Exceptional replay only
   // recomputes its values, then applies the density quotient pullback once.
   reverse_done=Product==1;
  }

  double total[D]{},local[D]{},dtotal[D]{},dlocal[D]{};int64_t group=-1;bool active=false;
  auto flush=[&](){for(int d=0;d<D;++d){total[d]+=local[d];local[d]=0;dtotal[d]+=dlocal[d];dlocal[d]=0;}};
  if(query_allowed(a.qkind[i],a.direction))groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){flush();group=current;}const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);T value[D]{},tangent[D]{};pair(i,j,dx,r,value,tangent,active,!reverse_done);for(int d=0;d<D;++d){local[d]+=double(value[d]);dlocal[d]+=double(tangent[d]);}});flush();
  finish(i,total,dtotal,active);
 }
 SPH_HD void operator()(int64_t i)const{if constexpr(Product==1){if(deterministic){for(int64_t q=0;q<rows;++q)row(q);return;}}row(i);}
};
struct Rows{const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;row.normalization=T(b.normalization);row.scheme=b.scheme;row.surface_mask=ptr<int32_t>(b.surface_mask);row.broadcast_q=b.fields[8].size(0)==1;row.broadcast_r=b.fields[9].size(0)==1;for(int k=0;k<Fields;++k)row.f[k]=ptr<T>(b.fields[k]);if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);}
 template<class T,int D,class Launch,class Source>void product(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,source);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,source);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,source);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())product(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)product(n,a,launch,neighborhood::csr_view<int64_t>(a));else product(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
#undef SPH_SURFACE_PRESSURE_FN
