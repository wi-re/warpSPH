#pragma once
#include "nt_mdbc.h"
#include "execution/atomic.h"
#include "math/explicit_ad.h"
#include "kernels/warp_derivatives.h"
namespace sph_native::frontend::mdbc {
constexpr int ProductSlots=OUTPUT+FIELDS;
struct ProductBuffers { Buffers primal;Tensor counts,bar;Tensors tangents,gradients;int64_t mask;bool jvp,deterministic; };
template<class T,int D,class Source>struct ProductRow {
 Operator<T,D> op;Source source;const int32_t* counts;const T* bar;const T* tangents[ProductSlots];T* gradients[ProductSlots];T* out;
 int64_t mask,rows;bool jvp,deterministic;
 SPH_HD T tangent(int slot,int64_t at)const{return tangents[slot]?tangents[slot][at]:T(0);}
 SPH_HD void add(int slot,int64_t at,T value)const{if(mask&(int64_t(1)<<slot)){if(deterministic)gradients[slot][at]+=value;else add_atomic(gradients[slot]+at,value);}}
 template<bool Reverse>SPH_HD void pair(int64_t i,int64_t j,T* sum)const{
  // Every branch/count is frozen at this linearization. Reuse the primal
  // admission instead of differentiating distance/mass/kernel predicates.
  typename Operator<T,D>::Accumulator admitted{};op.interact(op.prepare(i),j,{},admitted);
  using S=pair_ad::Number<T,Reverse,768>;explicit_ad::Trace<T,768> trace;
  auto leaf=[&](T value,int slot,int64_t at){return S::leaf(value,tangent(slot,at),&trace,slot,at,Reverse?bool(mask&(int64_t(1)<<slot)):bool(tangents[slot]));};
  const auto& a=op.a;T dx[D];warp_compat::displacement(a,i,j,dx);S x[D],normal[D],length2(0),vn(0),distance(0);
  for(int d=0;d<D;++d){x[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);
   if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-dx[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))x[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}x[d].v=dx[d];
   normal[d]=leaf(op.f[OFFSET][j*D+d],OUTPUT+OFFSET,j*D+d);length2+=normal[d]*normal[d];}
  const S length=pair_ad::sqrt(length2)+S(T(1e-12));
  for(int d=0;d<D;++d){normal[d]=explicit_ad::matrix_divide(-normal[d],length);distance+=x[d]*normal[d];vn+=(leaf(op.f[QVEL][i*D+d],OUTPUT+QVEL,i*D+d)-leaf(op.f[RVEL][j*D+d],OUTPUT+RVEL,j*D+d))*normal[d];}
  if constexpr(Reverse){
   // Warp replays the unused kernel/gradient/volume/spacing calculations
   // with zero adjoints. Preserve their NaN/Inf categories at singular
   // inputs without inventing derivatives of the admission predicates.
   auto f=[&](int k,int64_t at){return leaf(op.f[k][at],OUTPUT+k,at);};
   auto kernel=[&](S h,S& W,S (&G)[D]){
    T w=0,g[D]={},wx[D]={},wh=0,gx[D*D]={},gh[D]={};T radius=0;for(int c=0;c<D;++c)radius+=dx[c]*dx[c];radius=std::sqrt(radius);
    warp_compat::force_derivatives<T,D>(dx,radius,h.v,a.kernel,w,g,wx,wh,gx,gh);
    S args[D+1];T partial[D+1];for(int c=0;c<D;++c){args[c]=x[c];partial[c]=op.normalization*wx[c];}args[D]=h;partial[D]=op.normalization*wh;
    W=pair_ad::primitive(op.normalization*w,args,partial);
    for(int c=0;c<D;++c){for(int e=0;e<D;++e)partial[e]=op.normalization*gx[c*D+e];partial[D]=op.normalization*gh[c];G[c]=pair_ad::primitive(op.normalization*g[c],args,partial);}
   };
   const S hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);S W,G[D];
   if(a.support==14||a.support==15){S Wj,Gj[D];kernel(hi,W,G);kernel(hj,Wj,Gj);W=(W+Wj)/S(2);for(int c=0;c<D;++c)G[c]=(G[c]+Gj[c])/S(2);}
   else kernel(a.support==11?hi:a.support==12?hj:a.support==13?(hi+hj)/S(2):hi.v>hj.v?hi:hj,W,G);
   S raw[D];
   if(op.f[A]){const S aa=f(A,i);S poly(1);for(int c=0;c<D;++c)poly+=f(B,i*D+c)*x[c];const S aw=aa*W;
    for(int c=0;c<D;++c){S product(0);for(int e=0;e<D;++e)product+=f(GB,i*D*D+c*D+e)*x[e];raw[c]=aw*f(B,i*D+c)+(aa*poly)*G[c]+(poly*W)*f(GA,i*D+c)+aw*product;}W=aa*poly*W;
   }else for(int c=0;c<D;++c)raw[c]=G[c];
   if(op.f[L])for(int c=0;c<D;++c){S gradient(0);for(int e=0;e<D;++e)gradient+=f(L,i*D*D+c*D+e)*raw[e];}
   if(!op.f[VOLUME]&&op.f[RRHO]&&a.mass){const S volume=explicit_ad::divide(leaf(a.mass[j],MASS,j),f(RRHO,j));}
   const S spacing=pair_ad::pow(f(QMAS,i),S(T(1)/T(D)));
  }
  if(!admitted.count){if constexpr(Reverse){trace.reverse();for(int k=0;k<trace.inputs;++k){auto l=trace.leaves[k];add(l.slot,l.at,trace.nodes[l.node].bar);}}return;}
  S ratio=explicit_ad::divide(distance,length+S(T(1e-12)));
  // Warp clamp retains the input derivative at both endpoint equalities.
  if(ratio.v<T(.25))ratio=S(T(.25));else if(ratio.v>T(1))ratio=S(T(1));
  const S factor=-S(T(4))*ratio+S(T(3));
  for(int d=0;d<D;++d){const S value=-factor*vn*normal[d];if constexpr(Reverse){if(bar)value.seed(bar[i*D+d]/(T(counts[i*D])+T(1e-12)));}else sum[d]+=value.d;}
  if constexpr(Reverse){trace.reverse();for(int k=0;k<trace.inputs;++k){auto l=trace.leaves[k];add(l.slot,l.at,trace.nodes[l.node].bar);}}
 }
 SPH_HD void row(int64_t i)const{T sum[D]={};if(op.allowed(i))source.each(i,0,1,[&](neighborhood::Neighbor edge){if(reference_allowed(op.a.rkind[edge.reference],op.a.direction)){if(jvp)pair<false>(i,edge.reference,sum);else pair<true>(i,edge.reference,nullptr);}});
  if(jvp)for(int d=0;d<D;++d)out[i*D+d]=sum[d]/(T(counts[i*D])+T(1e-12));}
 SPH_HD void operator()(int64_t i)const{if(deterministic&&!jvp)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct ProductRows {
 const ProductBuffers& b;
 template<class T,int D,class Launch,class Source>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  ProductRow<T,D,Source> row{};row.op.a=a;row.op.normalization=T(b.primal.normalization);for(int k=0;k<FIELDS;++k)row.op.f[k]=ptr<T>(b.primal.fields[k]);
  row.source=source;row.counts=ptr<int32_t>(b.counts);row.bar=ptr<T>(b.bar);row.mask=b.mask;row.rows=n;row.jvp=b.jvp;row.deterministic=b.deterministic;row.out=b.jvp?b.primal.outputs[0].mutable_data_ptr<T>():nullptr;
  for(int k=0;k<ProductSlots;++k){row.tangents[k]=ptr<T>(b.tangents[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
  launch(b.deterministic&&!b.jvp?1:n,row);
 }
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{
  if(a.neighbors.wide)run(n,a,launch,neighborhood::csr_view<int64_t>(a));else run(n,a,launch,neighborhood::csr_view<int32_t>(a));
 }
};
}
