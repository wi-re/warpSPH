#pragma once
#include "native/csrc/grid.h"
#include "kernels/regularization.h"
#include "util/directionality.h"
#include "execution/atomic.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_sums_shape.h"
#include "modules/pesph/native/csrc_pressure/nt_pressure_force_gradient.h"
#include <type_traits>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPH_PRESSURE_DIAGONAL_FN __noinline__
#else
#define SPH_PRESSURE_DIAGONAL_FN
#endif
namespace sph_native::frontend::pressure_diagonal {
constexpr int Fields=3,Slots=OUTPUT+Fields;
struct Buffers{Tensors fields,grid,directions,gradients;Tensor bar,out;double normalization,width;int radius,product;int64_t mask,row_start;bool deterministic;};
template<class T,int D>struct Trace:pesph_sums::QuotientTrace<T,128>{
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
 RowArgs<T,D> a;Source source;const T* f[Fields];const T* directions[Slots];T* gradients[Slots];const T* bar;T* out;T normalization;int64_t rows,mask,row_start;bool deterministic;
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 template<class S,bool Reverse,int Mode>SPH_HD void gradient(const S (&x)[D],S h,T r,Trace<T,D>* trace,S (&g)[D])const{
  T v[D],dg[D],H[D*D],gh[D];
  for(int d=0;d<D;++d){if constexpr(Mode==0){v[d]=x[d];}else{v[d]=x[d].v;}}
  T width;if constexpr(Mode==0){width=h;}else{width=h.v;}
  pesph_force::raw_gradient<T,D>(v,r,width,a.kernel,dg,H,gh,Mode!=0);
  if constexpr(Mode==0){for(int d=0;d<D;++d)g[d]=dg[d];}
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
 template<int Mode>SPH_HD SPH_PRESSURE_DIAGONAL_FN void pair(int64_t i,int64_t j,const T (&raw)[D],T r,T& output,T& tangent,bool& active,T seed)const{
  constexpr bool Reverse=Mode==1;using Tape=Trace<T,D>;using Storage=std::conditional_t<Reverse,Tape,char>;Storage storage;Tape* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Mode==0,T,pesph_sums::Scalar<T,Reverse,128>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Mode==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at){return leaf(f[k][at],OUTPUT+k,at);};
  S dx[D];for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Mode==0)dx[d]=raw[d];else dx[d].v=raw[d];}
  const S hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  S G[D];
  if(a.support==14||a.support==15){S left[D],right[D],negative[D];gradient<S,Reverse,Mode>(dx,hi,r,trace,left);for(int d=0;d<D;++d)negative[d]=-dx[d];if(a.support==15)gradient<S,Reverse,Mode>(negative,hj,r,trace,right);else gradient<S,Reverse,Mode>(dx,hj,r,trace,right);for(int d=0;d<D;++d)G[d]=S(normalization)*(a.support==15?(left[d]-right[d])/S(2):(left[d]+right[d])/S(2));}
  else{gradient<S,Reverse,Mode>(dx,pairwise_support(hi,hj,a.support),r,trace,G);for(int d=0;d<D;++d)G[d]*=S(normalization);}
  S norm(0);for(int d=0;d<D;++d)norm+=G[d]*G[d];const S value=S(0)+field(0,j)*norm;
  if constexpr(Mode==0)output=value;
  else{output=value.v;if constexpr(Reverse){value.seed(seed);trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}else{tangent=value.d;active=value.node>=0;}}
 }

 SPH_HD void row(int64_t i)const{
  if(a.qkind[i]!=0)return;T total(0),local(0),dt(0),dl(0);int64_t group=-1;bool active=false;
  auto flush=[&](){total+=local;dt+=dl;local=T(0);dl=T(0);};
  groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){flush();group=current;}const auto j=edge.reference;if(a.rkind[j]!=0)return;T dx[D],value(0),tangent(0);bool pair_active=false;const T radius=warp_compat::displacement(a,i,j,dx);pair<Product==2?2:0>(i,j,dx,radius,value,tangent,pair_active,T(0));local+=value;dl+=tangent;active=active||pair_active;});flush();const auto g=i+row_start;
  if constexpr(Product==0){T norm(0);for(int d=0;d<D;++d)norm+=warp_compat::rounded_scalar_term(f[2][g*D+d]*f[2][g*D+d]);const T term=warp_compat::rounded_scalar_term(f[0][g]*total);out[i]=-(norm+term)/(f[1][g]*f[1][g]);}
  else{
   constexpr bool Reverse=Product==1;using S=pesph_sums::Scalar<T,Reverse,128>;using Storage=std::conditional_t<Reverse,Trace<T,D>,char>;Storage storage;Trace<T,D>* trace=nullptr;if constexpr(Reverse)trace=&storage;
   auto field=[&](int k,int64_t at){return S::leaf(f[k][at],directions[OUTPUT+k]?directions[OUTPUT+k][at]:T(0),trace,OUTPUT+k,at,Reverse?bool(mask&(int64_t(1)<<(OUTPUT+k))):bool(directions[OUTPUT+k]));};
   const S sum=S::leaf(total,dt,trace,-1,0,Reverse||active),volume=field(0,g),ratio=field(1,g);S norm(0);for(int d=0;d<D;++d){const S gradient=field(2,g*D+d);norm+=gradient*gradient;}
   const S value=-(norm+volume*sum)/(ratio*ratio);
   if constexpr(!Reverse)out[i]=value.d;
   else{
    T seed(0);value.seed(bar?bar[i]:T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];const T z=trace->nodes[l.node].bar;if(l.slot==-1)seed=z;else add(l.slot,l.at,z);}
    groups(source,i,[&](neighborhood::Neighbor edge,int64_t){const auto j=edge.reference;if(a.rkind[j]!=0)return;T dx[D],value(0),tangent(0);bool pair_active=false;const T radius=warp_compat::displacement(a,i,j,dx);pair<1>(i,j,dx,radius,value,tangent,pair_active,seed);});
   }
  }
 }
 SPH_HD void operator()(int64_t i)const{if constexpr(Product==1){if(deterministic){for(int64_t q=0;q<rows;++q)row(q);return;}}row(i);}
};
struct Rows{const Buffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{Row<T,D,Source,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;row.normalization=T(b.normalization);for(int k=0;k<Fields;++k)row.f[k]=ptr<T>(b.fields[k]);if constexpr(Product!=0)for(int k=0;k<Slots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);}
 template<class T,int D,class Launch,class Source>void product(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,source);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,source);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,source);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())product(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)product(n,a,launch,neighborhood::csr_view<int64_t>(a));else product(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
#undef SPH_PRESSURE_DIAGONAL_FN
