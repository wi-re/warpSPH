#include "nt_unused_volume.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::sum {
Tensors volume_zero(const OptionalTensors& geometry,const std::optional<Tensor>& density,const Tensors& transpose,int64_t support,int64_t direction){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&transpose.size()==3,"Invalid unused-volume layout");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);const auto& x=t[QX];const auto m=t[RX].size(0);
 if(density)vector(*density,x,x.scalar_type(),m,"reference density");
 vector(transpose[0],x,ScalarType::Long,m,"CSC offsets");vector(transpose[1],x,ScalarType::Int,m,"CSC counts");vector(transpose[2],x,ScalarType::Long,t[NEIGHBORS].numel(),"CSC queries");
 VolumeBuffers b{density?*density:Tensor{},transpose,{stable::new_zeros(x,{m}),stable::new_zeros(x,{m})}};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 volume_gpu(t,b,support,direction);
#else
 STD_TORCH_CHECK(false,"Build frontend GPU support for unused-volume replay");
#endif
 }else execute(VolumeRows{b},t,support,direction,6,CpuLauncher{},0);
 return b.bars;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("neighbor_unused_volume_zero_vjp(Tensor?[] geometry, Tensor? density, Tensor[] transpose, int support, int direction) -> Tensor[]");m.impl("neighbor_unused_volume_zero_vjp",TORCH_BOX(&volume_zero));}
}
