#pragma once
#include "nt_surface.h"
#include "native/csrc/grid.h"
#include "modules/util/native/csrc_sum/nt_sum.h"
#include "modules/util/native/csrc_sum/nt_unused_volume.h"
#include "execution/atomic.h"
namespace sph_native::frontend::surface {
constexpr int DilateSlots=OUTPUT+4;
struct DilateBuffers{Tensors fields,grid,directions,gradients;Tensor bar,out;double normalization,width;int radius,product;int64_t mask,row_start;bool deterministic,use_volume;};
template<class Source,class Visit>SPH_HD void dilate_groups(const Source& source,int64_t i,Visit visit){source.each(i,0,1,[&](neighborhood::Neighbor edge){visit(edge,int64_t(0));});}
template<class T,int D,class Visit>SPH_HD void dilate_groups(const grid::Sources<T,D>& source,int64_t i,Visit visit){source.each_group(i,0,1,visit);}
template<class T,int D,class Source,int Product>struct DilateRow{
 RowArgs<T,D> a;Source source;T normalization;const T* f[4];const T* bar;const T* directions[DilateSlots];T* gradients[DilateSlots];T* out;int64_t rows,mask;bool deterministic,use_volume;
 SPH_HD void add(int slot,int64_t at,T value)const{if(mask&(int64_t(1)<<slot)){if(deterministic)gradients[slot][at]+=value;else add_atomic(gradients[slot]+at,value);}}
 SPH_HD void row(int64_t i)const{
  if(!query_allowed(a.qkind[i],a.direction))return;
  sum::Mask<T,D> gate{};gate.a=a;gate.A=f[0];gate.B=f[1];gate.scale=normalization;
  T total=T(0),partial=T(0);int64_t group=-1;
  auto flush=[&](){total+=partial;partial=T(0);};
  dilate_groups(source,i,[&](neighborhood::Neighbor edge,int64_t current){
   if(current!=group){flush();group=current;}const auto j=edge.reference;
   if(!reference_allowed(a.rkind[j],a.direction))return;
   if(gate.admitted(i,j)){
    if constexpr(Product==0)partial+=f[2][j];
    else if constexpr(Product==2)partial+=directions[OUTPUT+2]?directions[OUTPUT+2][j]:T(0);
    else add(OUTPUT+2,j,bar?bar[i]:T(0));
   }
   if constexpr(Product==1){
    const auto b=sum::kernel_zero<T,D>(a,f[0],f[1],normalization,i,j);
    add(QH,i,b.bhi);add(RH,j,b.bhj);add(OUTPUT,i,b.bA);
    for(int d=0;d<D;++d){add(QX,i*D+d,b.bx[d]);add(RX,j*D+d,-b.bx[d]);add(OUTPUT+1,i*D+d,b.bB[d]);
     if(a.periodic[d]){const T wind=T(round((a.qx[i*D+d]-a.rx[j*D+d]-b.x[d])/(a.hi[d]-a.lo[d])));if(wind!=T(0)){add(LO,d,wind*b.bx[d]);add(HI,d,-wind*b.bx[d]);}}
    }
    if(!use_volume){T bm=T(0),br=T(0);sum::unused_volume(a.mass[j],f[3]?f[3][j]:T(0),bm,br);add(MASS,j,bm);add(OUTPUT+3,j,br);}
   }
  });
  if constexpr(Product!=1){flush();out[i]=total;}
 }
 SPH_HD void operator()(int64_t i)const{if(Product==1&&deterministic)for(int64_t q=0;q<rows;++q)row(q);else row(i);}
};
struct DilateRows{const DilateBuffers& b;
 template<class T,int D,class Launch,class Source,int Product>void run(int64_t n,RowArgs<T,D>a,const Launch& launch,Source source)const{
  DilateRow<T,D,Source,Product> row{};row.a=a;row.source=source;row.normalization=T(b.normalization);row.rows=n;row.mask=b.mask;row.deterministic=b.deterministic;row.use_volume=b.use_volume;row.bar=ptr<T>(b.bar);row.out=Product!=1?b.out.mutable_data_ptr<T>():nullptr;
  for(int k=0;k<4;++k)row.f[k]=ptr<T>(b.fields[k]);if constexpr(Product!=0)for(int k=0;k<DilateSlots;++k){row.directions[k]=ptr<T>(b.directions[k]);row.gradients[k]=b.gradients[k].defined()?b.gradients[k].mutable_data_ptr<T>():nullptr;}
  launch(Product==1&&b.deterministic?1:n,row);
 }
 template<class T,int D,class Launch,class Source>void source(int64_t n,RowArgs<T,D>a,const Launch& launch,Source src)const{switch(b.product){case 0:run<T,D,Launch,Source,0>(n,a,launch,src);break;case 1:run<T,D,Launch,Source,1>(n,a,launch,src);break;case 2:run<T,D,Launch,Source,2>(n,a,launch,src);break;}}
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{if(!b.grid.empty())source(n,a,launch,grid::sources(a,b.grid,b.width,b.radius));else if(a.neighbors.wide)source(n,a,launch,neighborhood::csr_view<int64_t>(a));else source(n,a,launch,neighborhood::csr_view<int32_t>(a));}
};
}
