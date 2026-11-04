#include "nt_layout.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::layout {
void gpu(const Tensors&,Tensor&,int);
Tensor forward(const Tensors& f,int64_t bits){STD_TORCH_CHECK(f.size()==4&&bits>=1&&bits<=21,"invalid Morton layout/bits");const auto& x=f[0];STD_TORCH_CHECK(x.dim()==2&&x.size(1)>=1&&x.size(1)<=3&&(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double),"invalid Morton positions");tensor(x,x,x.scalar_type(),"positions");vector(f[1],x,x.scalar_type(),x.size(1),"lower");vector(f[2],x,x.scalar_type(),x.size(1),"upper");vector(f[3],x,ScalarType::Bool,x.size(1),"periodic");Tensor out=stable::new_empty(x,{x.size(0)},ScalarType::Long);
 if(x.is_cuda()){
#ifdef WITH_CUDA
 gpu(f,out,bits);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else dispatch(f,out,bits,CpuLauncher{});return out;}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("morton_keys(Tensor[] fields, int bits) -> Tensor");m.impl("morton_keys",TORCH_BOX(&forward));}
}
