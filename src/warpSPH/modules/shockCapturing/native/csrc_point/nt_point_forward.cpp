#include "nt_point.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::shock_point {
void forward_gpu(const Tensors&,const Tensors&,int,double);
Tensors forward(const Tensor& velocity,const Tensor& gradient,double tiny){
 tensor(velocity,velocity,velocity.scalar_type(),"velocity Jacobian");STD_TORCH_CHECK(velocity.scalar_type()==ScalarType::Float||velocity.scalar_type()==ScalarType::Double,"velocity Jacobian must be float32/64");STD_TORCH_CHECK(velocity.dim()==3&&velocity.size(1)>=1&&velocity.size(1)<=3&&velocity.size(2)==velocity.size(1),"invalid velocity Jacobian shape");const auto n=velocity.size(0),D=velocity.size(1);tensor(gradient,velocity,velocity.scalar_type(),"pressure gradient");STD_TORCH_CHECK(gradient.dim()==2&&gradient.size(0)==n&&gradient.size(1)==D,"invalid pressure gradient shape");
 Tensors f{velocity,gradient},out{stable::new_empty(velocity,{n}),stable::new_empty(velocity,{n}),stable::new_empty(velocity,{n}),stable::new_empty(velocity,{n,D})};
 if(velocity.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(f,out,D,tiny);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else dispatch(f,out,D,tiny,CpuLauncher{});return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("shock_point(Tensor velocity, Tensor gradient, float tiny) -> Tensor[]");m.impl("shock_point",TORCH_BOX(&forward));}
}
