#pragma once
#include "nt_util.h"
#include "execution/atomic.h"
#include "modules/reconstruction/native/csrc_pair/nt_limiter.h"
#include <type_traits>
namespace sph_native::frontend::util {
constexpr int PhiSlots=OUTPUT+FIELDS;
struct PhiBuffers{Buffers primal;Tensor bar;Tensors tangents,gradients;int64_t mask;bool jvp,deterministic;};
template<class T,int D,class Source,bool Reverse>struct PhiRow{
 RowArgs<T,D> a;const T* jacobian;const T* balsara;Source source;
 const T* bar;const T* directions[PhiSlots];T* gradients[PhiSlots];T* out;
 T crit,fold,power;int policy,limiter;int64_t row_start,mask,rows;bool deterministic;
 SPH_HD void add(int k,int64_t at,T z)const{if(deterministic)gradients[k][at]+=z;else add_atomic(gradients[k]+at,z);}
 SPH_HD void row(int64_t i)const{
  int64_t count=0;source.each(i,0,1,[&](neighborhood::Neighbor edge){if(edge.reference!=i+row_start)++count;});T sum=0;
  source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(j==i+row_start)return;
   using Trace=pair_ad::Trace<T,768>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
   using S=pair_ad::Number<T,Reverse,768>;
   auto leaf=[&](T v,int k,int64_t at){return S::leaf(v,directions[k]?directions[k][at]:T(0),trace,k,at,Reverse?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
   S phi(1);
   if(policy!=1){T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],ji[D*D],jj[D*D];
    for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);
     if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}dx[d].v=raw[d];}
    for(int d=0;d<D*D;++d){ji[d]=leaf(jacobian[(i+row_start)*D*D+d],OUTPUT+JACOBIAN,(i+row_start)*D*D+d);jj[d]=leaf(jacobian[j*D*D+d],OUTPUT+JACOBIAN,j*D*D+d);}
    phi=reconstruction::pair_phi<S,D>(ji,jj,dx,leaf(a.qh[i],QH,i),leaf(a.rh[j],RH,j),S(crit),S(fold),limiter);
   }
   if(policy==3){const S b=S(T(.5))*(leaf(balsara[i+row_start],OUTPUT+BALSARA,i+row_start)+leaf(balsara[j],OUTPUT+BALSARA,j));if(b>S(0))phi*=S(1)-pair_ad::pow(b,S(power));}
   if constexpr(Reverse){phi.seed(bar?bar[i]/T(count>1?count:1):T(0));trace->reverse();for(int k=0;k<trace->inputs;++k){auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}}
   else sum+=phi.d;
  });
  if constexpr(!Reverse)out[i]=sum/T(count>1?count:1);
 }
 SPH_HD void operator()(int64_t i)const{if(Reverse&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct PhiRows{
 const PhiBuffers& b;
 template<class T,int D,class Launch,class Source,bool Reverse>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  PhiRow<T,D,Source,Reverse> row{};row.a=a;row.source=source;row.jacobian=ptr<T>(b.primal.fields[JACOBIAN]);row.balsara=ptr<T>(b.primal.fields[BALSARA]);row.bar=ptr<T>(b.bar);row.out=!Reverse?b.primal.outputs[0].mutable_data_ptr<T>():nullptr;
  row.crit=T(b.primal.params[1]);row.fold=T(b.primal.params[2]);row.power=T(b.primal.params[3]);row.policy=b.primal.policy;row.limiter=b.primal.limiter;row.row_start=b.primal.row_start;row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;
  for(int k=0;k<PhiSlots;++k){row.directions[k]=ptr<T>(b.tangents[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
  launch(Reverse&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{
  if(a.neighbors.wide){auto src=neighborhood::csr_view<int64_t>(a);if(b.jvp)run<T,D,Launch,decltype(src),false>(n,a,launch,src);else run<T,D,Launch,decltype(src),true>(n,a,launch,src);}
  else{auto src=neighborhood::csr_view<int32_t>(a);if(b.jvp)run<T,D,Launch,decltype(src),false>(n,a,launch,src);else run<T,D,Launch,decltype(src),true>(n,a,launch,src);}
 }
};
}
