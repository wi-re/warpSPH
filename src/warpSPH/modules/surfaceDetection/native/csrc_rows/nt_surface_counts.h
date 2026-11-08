#pragma once
#include "modules/surfaceDetection/native/csrc_rows/nt_surface_cover.h"
#include "modules/util/native/csrc_sum/nt_sum_zero.h"
#include "modules/util/native/csrc_sum/nt_unused_volume.h"
#include "math/explicit_ad.h"
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPH_COUNT_REPLAY __noinline__
#else
#define SPH_COUNT_REPLAY
#endif
namespace sph_native::frontend::surface {
constexpr int CountSlots=OUTPUT+4;
struct CountBuffers{Tensors fields,grid,directions,gradients;Tensor bar,out;double normalization,threshold,width;int radius,product,mode;int64_t mask,row_start;bool deterministic,use_volume;};
template<class T,int D,class Source,int Mode,int Product>struct CountRow{
 RowArgs<T,D> a;Source source;const T* f[4];T* gradients[CountSlots];T* out;T normalization,threshold;int64_t rows,mask,row_start;bool deterministic,use_volume;
 SPH_HD void add(int k,int64_t at,T value)const{if(mask&(int64_t(1)<<k)){if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}}
 SPH_HD SPH_COUNT_REPLAY void replay(int64_t i,int64_t j,const T (&raw)[D],T r)const{
  // Counts have no continuous output seed. Warp still replays the floating
  // expressions of a visited pair with zero local bars, including singulars.
  using Trace=explicit_ad::Trace<T,256>;using S=pair_ad::Number<T,true,256>;Trace trace;
  auto leaf=[&](T value,int k,int64_t at){return S::leaf(value,T(0),&trace,k,at,bool(mask&(int64_t(1)<<k)));};
  S q[D],ref[D],x[D],normal[D];
  auto minimum=[&](const S (&left)[D],const S (&right)[D],const T (&value)[D],S (&result)[D]){
   for(int d=0;d<D;++d){result[d]=left[d]-right[d];if(a.periodic[d]){const T winding=std::round((left[d].v-right[d].v-value[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))result[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}result[d].v=value[d];}
  };
  for(int d=0;d<D;++d){q[d]=leaf(a.qx[i*D+d],QX,i*D+d);ref[d]=leaf(a.rx[j*D+d],RX,j*D+d);normal[d]=leaf(f[2][i*D+d],OUTPUT+2,i*D+d);}
  minimum(q,ref,raw,x);
  S squared(0);for(int d=0;d<D;++d)squared+=x[d]*x[d];S radius=pair_ad::sqrt(squared);radius.v=r;
  if constexpr(Mode==1){
   const S den=r>T(1e-30)?radius:S(T(1e-30));
   // The dot is evaluated even though only its comparison changes the count.
   S cosine(0);for(int d=0;d<D;++d)cosine-=explicit_ad::matrix_divide(x[d],den)*normal[d];
  }else{
   const T xi=packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel);const S h=leaf(a.qh[i],QH,i);S target[D],tau[D],jt[D];T target_value[D],jt_value[D];
   for(int d=0;d<D;++d){target[d]=q[d]+explicit_ad::matrix_divide(normal[d]*h,S(xi));target_value[d]=target[d].v;tau[d]=normal[d]*S(0);}
   if constexpr(D==2){tau[0]=-normal[1];tau[1]=normal[0];}
   if constexpr(D==3){tau[0]=normal[1]*normal[2];tau[1]=-normal[0]*normal[2];tau[2]=normal[0]*normal[1];}
   const T rt=warp_compat::minimum_image_displacement<T,D>(a.rx+j*D,target_value,a.lo,a.hi,a.periodic,jt_value);
   minimum(ref,target,jt_value,jt);S squared_target(0);for(int d=0;d<D;++d)squared_target+=jt[d]*jt[d];S target_radius=pair_ad::sqrt(squared_target);target_radius.v=rt;
   S nd(0),td(0);for(int d=0;d<D;++d){nd+=normal[d]*jt[d];td+=tau[d]*jt[d];}
   // abs and the conditional normal length cannot create a nonzero bar, but
   // their dot products above retain the reference's zero-adjoint replay.
   const T limit=std::sqrt(T(2))*a.rh[j]/xi;const bool first=r>=limit&&rt<=a.rh[j]/xi,second=r<limit&&std::abs(nd.v)+std::abs(td.v)<a.rh[j]/xi;
   if((first||second)&&i+row_start!=j){S nn(0);for(int d=0;d<D;++d)nn+=normal[d]*normal[d];auto length=pair_ad::sqrt(nn);}
  }
  trace.reverse();for(int k=0;k<trace.inputs;++k){const auto l=trace.leaves[k];add(l.slot,l.at,trace.nodes[l.node].bar);}
  if constexpr(Mode==4){
   if(mask&((int64_t(1)<<QX)|(int64_t(1)<<RX)|(int64_t(1)<<QH)|(int64_t(1)<<RH)|(int64_t(1)<<LO)|(int64_t(1)<<HI)|(int64_t(1)<<OUTPUT)|(int64_t(1)<<(OUTPUT+1)))){
    const auto z=sum::kernel_zero(a,f[0],f[1],normalization,i,j);add(QH,i,z.bhi);add(RH,j,z.bhj);add(OUTPUT,i,z.bA);
    for(int d=0;d<D;++d){add(QX,i*D+d,z.bx[d]);add(RX,j*D+d,-z.bx[d]);add(OUTPUT+1,i*D+d,z.bB[d]);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-z.x[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0)){add(LO,d,winding*z.bx[d]);add(HI,d,-winding*z.bx[d]);}}}
   }
   if(!use_volume&&(mask&((int64_t(1)<<MASS)|(int64_t(1)<<(OUTPUT+3))))){T bm(0),br(0);sum::unused_volume(a.mass[j],f[3][j],bm,br);add(MASS,j,bm);add(OUTPUT+3,j,br);}
  }
 }
 SPH_HD void row(int64_t i)const{
  if constexpr(Product==2)return;
  if(!query_allowed(a.qkind[i],a.direction))return;
  source.each(i,0,1,[&](neighborhood::Neighbor edge){const auto j=edge.reference;if(!reference_allowed(a.rkind[j],a.direction))return;T dx[D];const T r=warp_compat::displacement(a,i,j,dx);const bool self=i+row_start==j;
   if constexpr(Mode==1){if(self||r>a.radius(i,j))return;}
   else if(r>=a.rh[j])return;
   if constexpr(Product==1){replay(i,j,dx,r);return;}
   if constexpr(Mode==1){T cosine(0);const T den=r>T(1e-30)?r:T(1e-30);for(int d=0;d<D;++d)cosine-=(dx[d]/den)*f[2][i*D+d];if(std::acos(std::fmin(std::fmax(cosine,T(-1)),T(1)))<=threshold)out[i]+=T(1);}
   else{
    const T xi=packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel),h=a.rh[j];T target[D],tau[D],jt[D];for(int d=0;d<D;++d){const T n=f[2][i*D+d];target[d]=a.qx[i*D+d]+n*a.qh[i]/xi;tau[d]=n*T(0);}
    const T* n=f[2]+i*D;if constexpr(D==2){tau[0]=-n[1];tau[1]=n[0];}if constexpr(D==3){tau[0]=n[1]*n[2];tau[1]=-n[0]*n[2];tau[2]=n[0]*n[1];}
    const T rt=warp_compat::minimum_image_displacement<T,D>(a.rx+j*D,target,a.lo,a.hi,a.periodic,jt),limit=std::sqrt(T(2))*h/xi;T nd(0),td(0),nn(0);for(int d=0;d<D;++d){nd+=n[d]*jt[d];td+=tau[d]*jt[d];nn+=n[d]*n[d];}
    if(((r>=limit&&rt<=h/xi)||(r<limit&&std::abs(nd)+std::abs(td)<h/xi))&&!self&&std::sqrt(nn)>T(.5))out[i]+=T(1);
   }
  });
 }
 SPH_HD void operator()(int64_t i)const{if constexpr(Product==1){if(deterministic){for(int64_t q=0;q<rows;++q)row(q);return;}}row(i);}
};
struct CountRows{const CountBuffers& b;
 template<class T,int D,class Launch,class Source,int Mode,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  CountRow<T,D,Source,Mode,Product> row{};row.a=a;row.source=source;row.rows=n;row.mask=b.mask;row.row_start=b.row_start;row.deterministic=b.deterministic;row.use_volume=b.use_volume;row.normalization=T(b.normalization);row.threshold=T(b.threshold);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;
  for(int k=0;k<4;++k)row.f[k]=ptr<T>(b.fields[k]);if constexpr(Product==1)for(int k=0;k<CountSlots;++k)row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;
  launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source,int Mode>void product(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{switch(b.product){case 0:run<T,D,Launch,Source,Mode,0>(n,a,launch,source);break;case 1:run<T,D,Launch,Source,Mode,1>(n,a,launch,source);break;case 2:run<T,D,Launch,Source,Mode,2>(n,a,launch,source);break;}}
 template<class T,int D,class Launch,class Source>void mode(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{if(b.mode==1)product<T,D,Launch,Source,1>(n,a,launch,source);else product<T,D,Launch,Source,4>(n,a,launch,source);}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())mode(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)mode(n,a,launch,neighborhood::csr_view<int64_t>(a));else mode(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}

#undef SPH_COUNT_REPLAY
