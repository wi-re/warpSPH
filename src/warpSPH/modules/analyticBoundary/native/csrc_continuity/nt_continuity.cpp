#include "nt_continuity.h"
namespace sph_native::frontend::wall_continuity {
OptionalTensors products(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t mode,int64_t threads){
 STD_TORCH_CHECK(v.size()==5&&directions.size()==5,"Wall continuity requires five input/direction slots");
 STD_TORCH_CHECK(mode>=0&&mode<=2&&mask>=0&&mask<16,"Invalid wall continuity product/mask");
 STD_TORCH_CHECK(threads==32||threads==64||threads==128||threads==256,"Invalid wall continuity block size");
 const auto& velocity=v[3];
 STD_TORCH_CHECK(velocity.is_cuda()&&(velocity.scalar_type()==ScalarType::Float||velocity.scalar_type()==ScalarType::Double),"Native wall continuity requires CUDA FP32/FP64");
 STD_TORCH_CHECK(velocity.dim()==2&&(velocity.size(1)==2||velocity.size(1)==3)&&v[0].dim()==3,"Wall continuity requires planar or spatial vectors");
 const auto N=velocity.size(0),D=velocity.size(1),B=v[0].size(0);
 for(int k=0;k<5;++k){
  STD_TORCH_CHECK(v[k].device()==velocity.device()&&v[k].scalar_type()==(k<4?velocity.scalar_type():ScalarType::Bool),"Wall continuity dtype/device mismatch");
  if(directions[k]){const auto& t=*directions[k];STD_TORCH_CHECK(k<4&&t.device()==velocity.device()&&t.scalar_type()==velocity.scalar_type()&&t.sizes()==v[k].sizes()&&t.is_contiguous(),"Invalid wall continuity direction");}
 }
 for(int k:{0,1})STD_TORCH_CHECK(v[k].dim()==3&&v[k].size(0)==B&&v[k].size(1)==N&&v[k].size(2)==D&&v[k].stride(2)==1,"Invalid wall continuity body vector shape/stride");
 STD_TORCH_CHECK(v[2].dim()==1&&v[2].size(0)==N&&velocity.stride(1)==1,"Invalid wall continuity particle shape/stride");
 STD_TORCH_CHECK(v[4].dim()==1&&v[4].size(0)==B,"Invalid wall continuity pinned mask");
 if(bar)STD_TORCH_CHECK(bar->device()==velocity.device()&&bar->scalar_type()==velocity.scalar_type()&&bar->sizes()==v[2].sizes()&&bar->is_contiguous(),"Invalid wall continuity cotangent");
 STD_TORCH_CHECK(mode!=1||bar.has_value(),"Wall continuity reverse requires a cotangent");
#ifdef WITH_CUDA
 return cuda_products(v,bar,directions,mask,int(mode),int(D),int(threads));
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("wall_continuity_products(Tensor[] inputs, Tensor? bar, Tensor?[] directions, int mask, int mode, int threads) -> Tensor?[]");m.impl("wall_continuity_products",TORCH_BOX(&products));}
}
