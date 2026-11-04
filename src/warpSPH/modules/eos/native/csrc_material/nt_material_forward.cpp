#include "nt_material.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::eos {
void gpu(const Tensors&,const Tensors&,int);
Tensors forward(const Tensors& f,int64_t source){STD_TORCH_CHECK(f.size()==4&&source>=0&&source<=3,"invalid EOS fields/source");const auto& x=f[0];STD_TORCH_CHECK(x.dim()==1&&(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double),"invalid EOS density");const auto n=x.numel();tensor(x,x,x.scalar_type(),"density");vector(f[1],x,ScalarType::Int,n,"materials");vector(f[2],x,x.scalar_type(),n,"source");tensor(f[3],x,x.scalar_type(),"gammas");STD_TORCH_CHECK(f[3].dim()==1&&f[3].numel()>0,"invalid EOS material table");Tensors out;for(int k=0;k<4;++k)out.push_back(stable::new_empty(x,{n}));
 if(x.is_cuda()){
#ifdef WITH_CUDA
 gpu(f,out,source);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else dispatch(f,out,source,CpuLauncher{});return out;}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("material_eos(Tensor[] fields, int source) -> Tensor[]");m.impl("material_eos",TORCH_BOX(&forward));}
}
