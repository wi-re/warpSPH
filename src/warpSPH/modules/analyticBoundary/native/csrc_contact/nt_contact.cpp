#include "nt_contact.h"
namespace sph_native::frontend::contact_impulse {
OptionalTensors products(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t mode,int64_t threads){
 STD_TORCH_CHECK(v.size()==12&&directions.size()==12,"Contact impulse requires twelve input/direction slots");
 STD_TORCH_CHECK(mode>=0&&mode<=2&&mask>=0&&mask<256,"Invalid contact product/mask");
 STD_TORCH_CHECK(threads==32||threads==64||threads==128||threads==256,"Invalid contact block size");
 const auto& x=v[0];STD_TORCH_CHECK(x.is_cuda()&&(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double),"Native contact requires CUDA FP32/FP64");
 STD_TORCH_CHECK(x.dim()==2&&(x.size(1)==2||x.size(1)==3)&&v[4].dim()==2,"Contact positions/centers require planar or spatial vectors");
 const auto N=x.size(0),D=x.size(1),B=v[4].size(0);
 for(int k=0;k<12;++k){
  const auto type=k<8?x.scalar_type():(k==10?ScalarType::Long:ScalarType::Bool);
  STD_TORCH_CHECK(v[k].device()==x.device()&&v[k].scalar_type()==type,"Contact dtype/device mismatch");
  if(directions[k]){const auto& d=*directions[k];STD_TORCH_CHECK(k<8&&d.device()==x.device()&&d.scalar_type()==x.scalar_type()&&d.sizes()==v[k].sizes()&&d.is_contiguous(),"Invalid contact direction");}
 }
 for(int k:{0,1,3,4,5})STD_TORCH_CHECK(v[k].dim()==2&&v[k].size(0)==(k<4?N:B)&&v[k].size(1)==D&&v[k].stride(1)==1,"Invalid contact vector shape/stride");
 for(int k:{2,8,9,10,11})STD_TORCH_CHECK(v[k].dim()==1&&v[k].size(0)==(k==11?B:N),"Invalid contact scalar/mask shape");
 STD_TORCH_CHECK(v[6].dim()==(D==2?1:2)&&v[6].size(0)==B&&(D==2||(v[6].size(1)==3&&v[6].stride(1)==1)),"Angular velocity requires [B] in 2D or [B,3] in 3D");
 STD_TORCH_CHECK(v[7].numel()==1,"Contact spacing must have one element");
 if(bar)STD_TORCH_CHECK(bar->device()==x.device()&&bar->scalar_type()==x.scalar_type()&&bar->sizes()==x.sizes()&&bar->is_contiguous(),"Invalid contact cotangent");
 STD_TORCH_CHECK(mode!=1||bar.has_value(),"Contact reverse requires a cotangent");
#ifdef WITH_CUDA
 return cuda_products(v,bar,directions,mask,int(mode),int(D),int(threads));
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("contact_impulse_products(Tensor[] inputs, Tensor? bar, Tensor?[] directions, int mask, int mode, int threads) -> Tensor?[]");m.impl("contact_impulse_products",TORCH_BOX(&products));}
}
