#pragma once
#include "nt_diffusion.h"
#include "native/csrc/grid.h"
#include "nt_density_kernel.h"
#include "math/pair_ad.h"
#include "execution/atomic.h"
#include <cmath>
#include <type_traits>
namespace sph_native::frontend::delta {
// Ordinary FP32 addition tree within contiguous blocks of eight. The partials
// represent disjoint terms, never high/low components or compensation residuals.
// Completed blocks and spatial groups retain their original traversal order.
struct DensityFloatSum {
 float one=0.f,two=0.f,four=0.f,blocks=0.f;unsigned count=0;
 SPH_HD void add(float x){const unsigned n=++count;
  if(n&1u){one=x;return;}x=one+x;
  if(n&2u){two=x;return;}x=two+x;
  if(n&4u){four=x;return;}blocks+=four+x;
 }
 SPH_HD float result()const{float tail=0.f;if(count&1u)tail=one;if(count&2u)tail=two+tail;if(count&4u)tail=four+tail;return blocks+tail;}
 SPH_HD void add(DensityFloatSum b){add(b.result());}
 SPH_HD bool finite()const{return std::isfinite(result());}
};
constexpr int DensitySlots=OUTPUT+FIELDS;
struct DensityBuffers{Buffers primal;Tensors grid;double width,normalization;int radius,product;Tensor bar;Tensors directions,gradients;int64_t mask;bool deterministic;};
// Device row scalars use the tensor precision. The Torch scalar-list binding
// supplies host doubles; convert once when constructing the typed launch payload,
// rather than copying double fields and narrowing inside each device pair.
template<class T>struct DensityParameters {
 T rho0,c0,alpha,cs,nu;int mode,scheme;bool inviscid,approach,morris,mask_field;
};
template<class T>DensityParameters<T> density_parameters(const Parameters& p){
 return {T(p.rho0),T(p.c0),T(p.alpha),T(p.cs),T(p.nu),p.mode,p.scheme,p.inviscid,p.approach,p.morris,p.mask_field};
}
template<class Source,class Visit>SPH_HD void density_groups(const Source& source,int64_t i,Visit visit){source.each(i,0,1,[&](neighborhood::Neighbor edge){visit(edge,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void density_groups(const grid::Sources<T,D>& source,int64_t i,Visit visit){source.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product,int Mode=0>struct DensityRow{
 RowArgs<T,D> a;const T* f[FIELDS];Source source;DensityParameters<T> p;T normalization;int64_t rows,mask;bool deterministic;
 const T *bar,*directions[DensitySlots];T *gradients[DensitySlots],*out;
 SPH_HD void add(int k,int64_t at,T value)const{if(deterministic)gradients[k][at]+=value;else add_atomic(gradients[k]+at,value);}
 SPH_HD void pair(int64_t i,int64_t j,T (&products)[D])const{
  constexpr bool Reverse=Product==1||(Product==2&&Mode==0);
  using Trace=pair_ad::Trace<T,768>;using Storage=std::conditional_t<Reverse,Trace,char>;Storage storage;Trace* trace=nullptr;if constexpr(Reverse)trace=&storage;
  using S=std::conditional_t<Product==0,T,pair_ad::Number<T,Reverse,768>>;
  auto leaf=[&](T value,int k,int64_t at)->S{if constexpr(Product==0)return value;else return S::leaf(value,directions[k]?directions[k][at]:T(0),trace,k,at,Product==1?bool(mask&(int64_t(1)<<k)):bool(directions[k]));};
  auto field=[&](int k,int64_t at)->S{return f[k]?leaf(f[k][at],OUTPUT+k,at):S(0);};
  T raw[D];warp_compat::displacement(a,i,j,raw);S dx[D],squared(0);
  for(int d=0;d<D;++d){dx[d]=leaf(a.qx[i*D+d],QX,i*D+d)-leaf(a.rx[j*D+d],RX,j*D+d);if(a.periodic[d]){const T winding=std::round((a.qx[i*D+d]-a.rx[j*D+d]-raw[d])/(a.hi[d]-a.lo[d]));if(winding!=T(0))dx[d]+=S(winding)*(leaf(a.lo[d],LO,d)-leaf(a.hi[d],HI,d));}if constexpr(Product==0)dx[d]=raw[d];else dx[d].v=raw[d];squared+=dx[d]*dx[d];}
  using std::sqrt;const S radius=sqrt(squared),hi=leaf(a.qh[i],QH,i),hj=leaf(a.rh[j],RH,j);
  auto kernel=[&](const S (&delta)[D],S h,S& w,S (&g)[D]){
   T d[D];for(int c=0;c<D;++c){if constexpr(Product==0)d[c]=delta[c];else d[c]=delta[c].v;}
   T r,hv;if constexpr(Product==0){r=radius;hv=h;}else{r=radius.v;hv=h.v;}
   T value[D]={},weight=0,wx[D]={},wh=0;density_gradient_value<T,D>(d,r,hv,a.kernel,value);
   if(f[A])warp_compat::value_derivatives<T,D>(d,r,hv,a.kernel,weight,wx,wh);
   if constexpr(Product==0){w=weight;for(int c=0;c<D;++c)g[c]=value[c];}
   else{T gx[D*D]={},gh[D]={};density_gradient_partials<T,D>(d,r,hv,a.kernel,gx,gh);
    S inputs[D+1];for(int c=0;c<D;++c)inputs[c]=delta[c];inputs[D]=h;
    T partial[D+1];for(int c=0;c<D;++c)partial[c]=wx[c];partial[D]=wh;w=f[A]?pair_ad::primitive(weight,inputs,partial):S(0);
    for(int c=0;c<D;++c){for(int e=0;e<D;++e)partial[e]=gx[c*D+e];partial[D]=gh[c];g[c]=pair_ad::primitive(value[c],inputs,partial);}
   }
  };
  S w(0),g[D];if(a.support==14||a.support==15){S left[D],right[D],reverse[D],wi(0),wj(0);kernel(dx,hi,wi,left);
   if(a.support==15){for(int c=0;c<D;++c)reverse[c]=-dx[c];kernel(reverse,hj,wj,right);for(int c=0;c<D;++c)g[c]=(left[c]-right[c])/S(2);}
   else{kernel(dx,hj,wj,right);for(int c=0;c<D;++c)g[c]=(left[c]+right[c])/S(2);}w=(wi+wj)/S(2);
  }else kernel(dx,pairwise_support(hi,hj,a.support),w,g);
  w*=S(normalization);for(int c=0;c<D;++c)g[c]*=S(normalization);
  if(f[A]){const S coefficient=field(A,i),Aw=coefficient*w;S polynomial(1),Bv[D],gradA[D],gradB[D*D];
   for(int c=0;c<D;++c){Bv[c]=field(B,i*D+c);polynomial+=Bv[c]*dx[c];gradA[c]=field(GA,i*D+c);}
   for(int c=0;c<D*D;++c)gradB[c]=field(GB,i*D*D+c);
   for(int c=0;c<D;++c){S product(0);for(int e=0;e<D;++e)product+=gradB[c*D+e]*dx[e];g[c]=Aw*Bv[c]+(coefficient*polynomial)*g[c]+(polynomial*w)*gradA[c]+Aw*product;}
  }
  if(f[L]){S corrected[D];for(int c=0;c<D;++c){corrected[c]=S(0);for(int e=0;e<D;++e)corrected[c]+=field(L,i*D*D+c*D+e)*g[e];}for(int c=0;c<D;++c)g[c]=corrected[c];}
  const S volume=f[VOLUME]?field(VOLUME,j):leaf(a.mass[j],MASS,j)/field(RRHO,j);S value[D];for(int c=0;c<D;++c){value[c]=S(0);products[c]=T(0);}
  if constexpr(Mode==0){
   const S fi=f[QFIELD]?field(QFIELD,i):field(QRHO,i),fj=f[RFIELD]?field(RFIELD,j):field(RRHO,j);
   S sums[D],gravity[D];for(int c=0;c<D;++c){sums[c]=S(0);gravity[c]=S(0);
    if(p.scheme==0||p.scheme==3||p.scheme==5)sums[c]=field(QGRL,i*D+c)+field(RGRL,j*D+c);
    else if(p.scheme==1||p.scheme==4)sums[c]=field(QGR,i*D+c)+field(RGR,j*D+c);
    if(p.scheme==7)gravity[c]=field(GRAVITY,i*D+c);
   }
   value[0]=density_flux(fi,fj,volume,dx,radius,hi,g,sums,gravity,p.scheme,S(p.rho0),S(p.c0));
  }else{
   S dv[D];for(int c=0;c<D;++c)dv[c]=field(QVEL,i*D+c)-field(RVEL,j*D+c);
   velocity_flux(volume,field(QRHO,i),field(RRHO,j),dx,hi,g,dv,p,S(packing_ratio<T>(a.kernel)*kernel_scale<T,D>(a.kernel)),value);
  }
  constexpr int Outputs=Mode==0?1:D;
  if constexpr(Product==0){for(int c=0;c<Outputs;++c)products[c]=value[c];}
  else if constexpr(Product==1){for(int c=0;c<Outputs;++c)value[c].seed(bar?bar[i*Outputs+c]:T(0));trace->reverse();
   for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];add(l.slot,l.at,trace->nodes[l.node].bar);}
  }else if constexpr(Mode==1){for(int c=0;c<D;++c)products[c]=value[c].d;}
  else{value[0].seed(T(1));trace->reverse();for(int k=0;k<trace->inputs;++k){const auto l=trace->leaves[k];products[0]+=trace->nodes[l.node].bar*directions[l.slot][l.at];}}

 }
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;
  // Qualified 2D scalar density reduction. Other dimensions retain their
  // original precision policy until their own product/trajectory controls pass.
  if constexpr(std::is_same_v<T,float>&&D==2&&Mode==0&&Product!=1){
   DensityFloatSum total,local;int64_t group=-1;
   density_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){
    if(current!=group){total.add(local);local=DensityFloatSum{};group=current;}
    const auto j=edge.reference;if(reference_allowed(a.rkind[j],a.direction)){T values[D];pair(i,j,values);local.add(values[0]);}
   });
   total.add(local);const float value=total.result();
   if(total.finite()&&std::isfinite(value)){out[i]=value;return;}
   // Explicit exceptional control: preserve the original serial FP64 row on
   // nonfinite input/intermediate overflow, including its nonfinite category.
  }
  // Qualified 2D velocity reduction, preserving each component's group order.
  if constexpr(std::is_same_v<T,float>&&D==2&&Mode==1&&Product!=1){
   DensityFloatSum total[D],local[D];int64_t group=-1;
   density_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){
    if(current!=group){for(int c=0;c<D;++c){total[c].add(local[c]);local[c]=DensityFloatSum{};}group=current;}
    const auto j=edge.reference;if(reference_allowed(a.rkind[j],a.direction)){T values[D];pair(i,j,values);for(int c=0;c<D;++c)local[c].add(values[c]);}
   });
   float values[D];bool finite=true;
   for(int c=0;c<D;++c){total[c].add(local[c]);values[c]=total[c].result();finite=finite&&total[c].finite()&&std::isfinite(values[c]);}
   if(finite){for(int c=0;c<D;++c)out[i*D+c]=values[c];return;}
   // Any exceptional component replays the original entire FP64 vector row.
  }
  double total[D]={},local[D]={};int64_t group=-1;
  density_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){if(current!=group){for(int c=0;c<D;++c){total[c]+=local[c];local[c]=0;}group=current;}const auto j=edge.reference;
   if(reference_allowed(a.rkind[j],a.direction)){T values[D];pair(i,j,values);for(int c=0;c<D;++c)local[c]+=double(values[c]);}
  });
  if constexpr(Product!=1){constexpr int Outputs=Mode==0?1:D;for(int c=0;c<Outputs;++c)out[i*Outputs+c]=T(total[c]+local[c]);}

 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
template<int Mode>struct DiffusionRows{
 const DensityBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  DensityRow<T,D,Source,Product,Mode> row{};row.a=a;row.source=source;row.p=density_parameters<T>(b.primal.parameters);row.normalization=T(b.normalization);row.mask=b.mask;row.rows=n;row.deterministic=b.deterministic;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.primal.output.mutable_data_ptr<T>():nullptr;
  for(int k=0;k<FIELDS;++k)row.f[k]=ptr<T>(b.primal.fields[k]);if constexpr(Product!=0)for(int k=0;k<DensitySlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
using DensityRows=DiffusionRows<0>;using VelocityRows=DiffusionRows<1>;
}
