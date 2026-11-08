#pragma once
#include "native/csrc/grid.h"
#include "kernels/regularization.h"
#include "util/directionality.h"
#include "execution/atomic.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_sums_shape.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_force_gradient.h"
#include <type_traits>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPH_CONTACT_DIAGONAL_FN __noinline__
#else
#define SPH_CONTACT_DIAGONAL_FN
#endif
namespace sph_native::frontend::contact_diagonal {
constexpr int Fields=5,Slots=OUTPUT+Fields;
struct Buffers{Tensors fields,grid,directions,gradients;Tensor bar,out;double normalization,width;int radius,product;int64_t mask,row_start;bool deterministic;};
// Preserve the fused arithmetic of Warp's generated scalar-kernel reverse.
// The dynamic tape's separated updates amplify cancellation near q=1.
template<class T>SPH_HD T viscosity_reverse(T q,T bar){
 T adj_q(0),inverse=T(.5)/q;adj_q-=bar*inverse/q;
 adj_q+=warp_compat::rounded_scalar_term(q*bar);adj_q+=warp_compat::rounded_scalar_term(q*bar);
 T cubic_bar(0);cubic_bar+=T(-.5)*bar;T q2=q*q,adj_q2(0);adj_q2+=warp_compat::rounded_scalar_term(q*cubic_bar);adj_q+=warp_compat::rounded_scalar_term(q2*cubic_bar);
 adj_q+=warp_compat::rounded_scalar_term(q*adj_q2);adj_q+=warp_compat::rounded_scalar_term(q*adj_q2);return adj_q;
}
template<class T,int D>struct Trace:pesph_sums::QuotientTrace<T,512>{
 unsigned char viscosity[512]={};
 struct Gradient{int end,input[D+1],output[D];T jac[(D+1)*D];};Gradient gradients[2];int gradient_count=0;
 SPH_HD void reverse(){for(int n=this->count-1;n>=0;--n){
  int block=-1;for(int k=0;k<gradient_count;++k)if(gradients[k].end==n)block=k;
  if(viscosity[n]){const auto x=this->nodes[n];if(x.a>=0)this->nodes[x.a].bar+=viscosity_reverse(x.da,x.bar);}
  else if(block>=0){
   // Warp's custom gradient pullback materializes one matrix-vector product
   // and one scalar dot, rather than scattering each output separately.
   const auto& g=gradients[block];for(int k=0;k<D+1;++k)if(g.input[k]>=0){T sum(0);for(int d=0;d<D;++d)sum+=warp_compat::rounded_scalar_term(g.jac[k*D+d]*this->nodes[g.output[d]].bar);this->nodes[g.input[k]].bar+=sum;}
  }else{const auto x=this->nodes[n];if(this->quotient[n]){if(x.a>=0)this->nodes[x.a].bar+=x.bar/x.da;if(x.b>=0)this->nodes[x.b].bar-=x.bar*x.db/x.da;}else{if(x.a>=0)this->nodes[x.a].bar+=warp_compat::rounded_scalar_term(x.da*x.bar);if(x.b>=0)this->nodes[x.b].bar+=warp_compat::rounded_scalar_term(x.db*x.bar);}}
 }}
};
template<class Source,class Visit>SPH_HD void groups(const Source& src,int64_t i,Visit visit){src.each(i,0,1,[&](neighborhood::Neighbor e){visit(e,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void groups(const grid::Sources<T,D>& src,int64_t i,Visit visit){src.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product>struct Row{
 RowArgs<T,D> a;Source source;const T* f[Fields];const T* directions[Slots];T* gradients[Slots];const T* bar;T* out;T normalization;int64_t rows,mask,row_start;bool deterministic;
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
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
 template<class S>SPH_HD S shape(S q)const{
  if(a.kernel==40){
   if constexpr(Product==0)return pesph_sums::shape_0<S,D>(q,40);
   else{S value(pesph_sums::shape_0<T,D>(q.v,40));if(q.node>=0){if constexpr(Product==1){auto* trace=static_cast<Trace<T,D>*>(q.trace);value.trace=trace;value.node=trace->record(q.node,-1,q.v,T(0));trace->viscosity[value.node]=1;}else{value.node=0;value.d=viscosity_reverse(q.v,T(1))*q.d;}}return value;}
  }

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return pesph_sums::shape_0<S,D>(q,a.kernel);
#else
  if(a.kernel!=41)return pesph_sums::shape_0<S,D>(q,a.kernel);
  const S left=pesph_sums::integer_power(S(1)-q,3),right=pesph_sums::integer_power(q,3);
  if(q<S(.5)){
   S product=(S(2)*left)*right;
   // A shared out-of-line shape template can come from another translation
   // unit. Materialize this operator-owned value before cohesion's subtract.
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
 template<bool Self>SPH_HD SPH_CONTACT_DIAGONAL_FN void pair(int64_t i,int64_t j,const T (&raw)[D],T r,T& output)const{
  constexpr bool Reverse=Product==1;using Tape=Trace<T,D>;using Storage=std::conditional_t<Reverse,Tape,char>;Storage storage;Tape* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pesph_sums::Scalar<T,Reverse,512>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at){return leaf(f[k][at],OUTPUT+k,at);};
  S G[D];if constexpr(!Self){S dx[D];for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];}
  const S hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  if(a.support==14||a.support==15){S left[D],right[D],negative[D];gradient<S,Reverse>(dx,hi,r,trace,left);for(int d=0;d<D;++d)negative[d]=-dx[d];if(a.support==15)gradient<S,Reverse>(negative,hj,r,trace,right);else gradient<S,Reverse>(dx,hj,r,trace,right);for(int d=0;d<D;++d)G[d]=S(normalization)*(a.support==15?(left[d]-right[d])/S(2):(left[d]+right[d])/S(2));}
  else{gradient<S,Reverse>(dx,pairwise_support(hi,hj,a.support),r,trace,G);for(int d=0;d<D;++d)G[d]*=S(normalization);}
  }else for(int d=0;d<D;++d)G[d]=field(2,(i+row_start)*D+d);
  const auto at=Self?i+row_start:j;T raw_contact[D];const T contact_radius=warp_compat::minimum_image_displacement<T,D>(a.qx+i*D,f[3]+at*D,a.lo,a.hi,a.periodic,raw_contact);S contact_dx[D];
  for(int d=0;d<D;++d){contact_dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-field(3,at*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-f[3][at*D+d]-raw_contact[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))contact_dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)contact_dx[d]=raw_contact[d];else contact_dx[d].v=raw_contact[d];}
  S radius(contact_radius);if constexpr(Product!=0){const T eps=sizeof(T)==4?T(1e-7):T(1e-15),den=contact_radius>eps?contact_radius:eps;T partial[D];for(int d=0;d<D;++d)partial[d]=raw_contact[d]/den;radius=pesph_sums::primitive(contact_radius,contact_dx,partial);}
  const S h=Self?leaf(a.qh[i],QH,i):leaf(a.rh[j],RH,j),weight=kernel(radius,h,h),interpolation=field(0,i+row_start)*weight/field(4,at);
  S dot(0);for(int d=0;d<D;++d)dot+=G[d]*field(1,at*D+d);
  const S value=Self?interpolation*dot:S(0)+(field(0,j)*interpolation)*dot;
  if constexpr(Product==0)output=value;
  else if constexpr(Reverse){value.seed(bar?(Self?-bar[i]:bar[i]):T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
  else output=value.d;
 }

 SPH_HD void row(int64_t i)const{
  if(a.qkind[i]!=0)return;T total(0),local(0);int64_t group=-1;
  auto flush=[&](){total+=local;local=T(0);};
  groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){flush();group=current;}const auto j=edge.reference;if(a.rkind[j]!=0||!(f[4][j]>T(0)))return;T dx[D];const T radius=warp_compat::displacement(a,i,j,dx);T value(0);pair<false>(i,j,dx,radius,value);if constexpr(Product!=1)local+=value;});flush();
  T self(0);if(f[4][i+row_start]>T(0)){T unused[D]={};pair<true>(i,0,unused,T(0),self);}
  if constexpr(Product!=1)out[i]=total-self;
 }
 SPH_HD void operator()(int64_t i)const{if constexpr(Product==1){if(deterministic){for(int64_t q=0;q<rows;++q)row(q);return;}}row(i);}
};
struct Rows{const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;row.normalization=T(b.normalization);for(int k=0;k<Fields;++k)row.f[k]=ptr<T>(b.fields[k]);if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);}
 template<class T,int D,class Launch,class Source>void product(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,source);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,source);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,source);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())product(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)product(n,a,launch,neighborhood::csr_view<int64_t>(a));else product(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
#undef SPH_CONTACT_DIAGONAL_FN
