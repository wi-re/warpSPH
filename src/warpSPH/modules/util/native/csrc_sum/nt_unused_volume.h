#pragma once
#include "execution/dispatch.h"
#include "util/directionality.h"
namespace sph_native::frontend::sum {
// Warp adj_div reuses its primal quotient even for a zero output adjoint.
template<class T>SPH_HD void unused_volume(T mass,T density,T& bar_mass,T& bar_density){
 const T quotient=mass/density,zero=T(0);
 bar_mass+=zero/density;bar_density-=zero*quotient/density;
}
struct VolumeBuffers{Tensor density;Tensors transpose,bars;};
template<class T,int D>struct VolumeRow{
 RowArgs<T,D> a;const T* density;IndexView offsets,queries;const int32_t* counts;T* mass_bar;T* density_bar;
 SPH_HD void operator()(int64_t j)const{
  T bm=T(0),br=T(0);
  if(reference_allowed(a.rkind[j],a.direction))for(int k=0;k<counts[j];++k){const auto i=queries[offsets[j]+k];if(query_allowed(a.qkind[i],a.direction))unused_volume(a.mass[j],density?density[j]:T(0),bm,br);}
  mass_bar[j]=bm;density_bar[j]=br;
 }
};
struct VolumeRows{const VolumeBuffers& b;template<class T,int D,class Launch>void operator()(int64_t,RowArgs<T,D>a,const Launch& launch)const{
 launch(a.references,VolumeRow<T,D>{a,ptr<T>(b.density),index_view(b.transpose[0]),index_view(b.transpose[2]),ptr<int32_t>(b.transpose[1]),b.bars[0].mutable_data_ptr<T>(),b.bars[1].mutable_data_ptr<T>()});
}};
void volume_gpu(const Tensors&,const VolumeBuffers&,int,int);
}
