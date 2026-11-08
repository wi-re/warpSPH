#pragma once
#include "nt_liu.h"
#include "execution/atomic.h"
#include "kernels/warp_derivatives.h"
#include "math/explicit_ad.h"
namespace sph_native::frontend::liu {
constexpr int ProductSlots=OUTPUT+FIELDS;
struct ProductBuffers { Buffers primal; Tensors bars,tangents,gradients; int64_t mask; bool jvp,deterministic; };
template<class T,int D,class Source>struct ProductRow {
 Operator<T,D> op;Source source;const T* bars[3];const T* tangents[ProductSlots];T* gradients[ProductSlots];T* out[3];
 int64_t mask,rows;bool jvp,deterministic;
 SPH_HD T tangent(int slot,int64_t at)const{return tangents[slot]?tangents[slot][at]:T(0);}
 SPH_HD void add(int slot,int64_t at,T value)const{if(mask&(int64_t(1)<<slot)){if(deterministic)gradients[slot][at]+=value;else add_atomic(gradients[slot]+at,value);}}
 template<bool Reverse>SPH_HD void pair(int64_t i,int64_t j,T* sum)const {
  using S=pair_ad::Number<T,Reverse,768>;explicit_ad::Trace<T,768> trace;
  auto leaf=[&](T v,int slot,int64_t at){return S::leaf(v,tangent(slot,at),&trace,slot,at,Reverse?bool(mask&(int64_t(1)<<slot)):bool(tangents[slot]));};
  const auto& a=op.a;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);S x[D];
  for(int d=0;d<D;++d){x[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);
   if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-dx[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))x[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}x[d].v=dx[d];}
  const S h=leaf(a.rh[j],RH,j);S args[D+1];for(int d=0;d<D;++d)args[d]=x[d];args[D]=h;
  T w=0,g[D]={},wx[D]={},wh=0,gx[D*D]={},gh[D]={};
  warp_compat::force_derivatives<T,D>(dx,r,h.v,a.kernel,w,g,wx,wh,gx,gh);
  // The primal has a factored Wendland fast path. Its force custom adjoint
  // uses analytic dW/dq and d2W/dq2 too; a generic product-rule jet loses
  // the O(q) slope to cancellation outside the core's origin expansion.
  if(a.kernel==0&&h.v>T(0)&&r<=h.v){
   const T q=r/h.v,z=T(1)-q,C=normalization<T,D>(0),eps=sizeof(T)==4?T(1e-7):T(1e-15),den=r>eps?r:eps;
   T d1,d2;if constexpr(D==1){d1=-T(12)*q*z*z;d2=-T(12)*(T(3)*q*q-T(4)*q+T(1));}
   else{d1=-T(20)*q*z*z*z;d2=T(20)*(T(4)*q-T(1))*z*z;}
   const T k1=C*d1/power<T,D>(h.v,D+1),k2=C*d2/power<T,D>(h.v,D+2);
   for(int c=0;c<D;++c){g[c]=dx[c]/den*k1;gh[c]=-dx[c]/den*C*(q*d2+T(D+1)*d1)/power<T,D>(h.v,D+2);
    for(int e=0;e<D;++e){T aa=dx[c]*dx[e]/(r*r+eps*eps*h.v*h.v);if(q<eps&&c==e)aa=T(1);
     const T bb=-dx[c]*dx[e]/(r*r*r+eps*eps*eps*h.v*h.v*h.v)+(c==e?T(1)/(r+eps*eps*h.v):T(0));gx[c*D+e]=aa*k2+bb*k1;}
   }
  }

  T partial[D+1];for(int d=0;d<D;++d)partial[d]=op.normalization*wx[d];partial[D]=op.normalization*wh;
  S W=pair_ad::primitive(op.normalization*w,args,partial),G[D],raw[D];
  for(int d=0;d<D;++d){for(int e=0;e<D;++e)partial[e]=op.normalization*gx[d*D+e];partial[D]=op.normalization*gh[d];G[d]=pair_ad::primitive(op.normalization*g[d],args,partial);}
  auto f=[&](int k,int64_t at){return leaf(op.f[k][at],OUTPUT+k,at);};
  if(op.f[A]){const S aa=f(A,i);S p(1);for(int d=0;d<D;++d)p+=f(B,i*D+d)*x[d];const S aw=aa*W;
   for(int d=0;d<D;++d){S product(0);for(int e=0;e<D;++e)product+=f(GB,i*D*D+d*D+e)*x[e];raw[d]=aw*f(B,i*D+d)+(aa*p)*G[d]+(p*W)*f(GA,i*D+d)+aw*product;}W=aa*p*W;
  }else for(int d=0;d<D;++d)raw[d]=G[d];
  if(op.f[L])for(int d=0;d<D;++d){G[d]=S(0);for(int e=0;e<D;++e)G[d]+=f(L,i*D*D+d*D+e)*raw[e];}else for(int d=0;d<D;++d)G[d]=raw[d];
  const S V=op.f[VOLUME]?f(VOLUME,j):explicit_ad::divide(leaf(a.mass[j],MASS,j),f(RRHO,j)),Q=f(VALUE,j);
  auto emit=[&](int output,int k,S value){if constexpr(Reverse){if(bars[output])value.seed(bars[output][i*(output==0?1:output==1?D+1:(D+1)*(D+1))+k]);}else sum[(output==0?0:output==1?1:D+2)+k]+=value.d;};
  emit(0,0,V*W);emit(1,0,V*Q*W);for(int d=0;d<D;++d)emit(1,d+1,V*Q*G[d]);
  emit(2,0,V*W);for(int d=0;d<D;++d){emit(2,(d+1)*(D+1),V*G[d]);emit(2,d+1,-V*x[d]*W);for(int e=0;e<D;++e)emit(2,(d+1)*(D+1)+e+1,-V*(x[d]*G[e]));}
  if constexpr(Reverse){trace.reverse();for(int k=0;k<trace.inputs;++k){auto l=trace.leaves[k];add(l.slot,l.at,trace.nodes[l.node].bar);}}
 }
 SPH_HD void row(int64_t i)const{T sum[1+(D+1)+(D+1)*(D+1)]={};source.each(i,0,1,[&](neighborhood::Neighbor edge){if(reference_allowed(op.a.rkind[edge.reference],op.a.direction)){if(jvp)pair<false>(i,edge.reference,sum);else pair<true>(i,edge.reference,nullptr);}});
  if(jvp){out[0][i]=sum[0];for(int k=0;k<D+1;++k)out[1][i*(D+1)+k]=sum[1+k];for(int k=0;k<(D+1)*(D+1);++k)out[2][i*(D+1)*(D+1)+k]=sum[D+2+k];}}
 SPH_HD void operator()(int64_t i)const{if(deterministic&&!jvp)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct ProductRows {
 const ProductBuffers& b;
 template<class T,int D,class Launch,class Source>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  ProductRow<T,D,Source> row{};row.op.a=a;row.op.normalization=T(b.primal.normalization);for(int k=0;k<FIELDS;++k)row.op.f[k]=ptr<T>(b.primal.fields[k]);
  row.source=source;row.mask=b.mask;row.rows=n;row.jvp=b.jvp;row.deterministic=b.deterministic;
  for(int k=0;k<3;++k){row.bars[k]=ptr<T>(b.bars[k]);row.out[k]=b.jvp?b.primal.outputs[k].mutable_data_ptr<T>():nullptr;}
  for(int k=0;k<ProductSlots;++k){row.tangents[k]=ptr<T>(b.tangents[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
  launch(b.deterministic&&!b.jvp?1:n,row);
 }
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{
  if(!b.primal.grid.empty())run(n,a,launch,grid::sources(a,b.primal.grid,b.primal.width,b.primal.radius));
  else if(a.neighbors.wide)run(n,a,launch,neighborhood::csr_view<int64_t>(a));else run(n,a,launch,neighborhood::csr_view<int32_t>(a));
 }
};
}
