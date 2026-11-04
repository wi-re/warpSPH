#include "nt_pairs.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::shift_pairs {
void gpu(const Tensors&,const Tensors&,int,int);
Tensors forward(const Tensors& f,int64_t kernel) {
    STD_TORCH_CHECK(f.size()==7&&valid_kernel(kernel),"invalid shifting pair layout/kernel");const auto& x=f[0];
    STD_TORCH_CHECK(x.dim()==2&&x.size(1)>=1&&x.size(1)<=3&&(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double)&&(x.device().is_cpu()||x.is_cuda()),"invalid shifting pair geometry");
    tensor(x,x,x.scalar_type(),"positions");const auto n=x.size(0),D=x.size(1),edges=f[5].numel();
    vector(f[1],x,x.scalar_type(),n,"supports");vector(f[2],x,x.scalar_type(),D,"lower bounds");vector(f[3],x,x.scalar_type(),D,"upper bounds");vector(f[4],x,ScalarType::Bool,D,"periodicity");
    for(int k=5;k<7;++k) {
        STD_TORCH_CHECK(f[k].scalar_type()==ScalarType::Int||f[k].scalar_type()==ScalarType::Long,"pair IDs must be int32/int64");
        vector(f[k],x,f[k].scalar_type(),edges,"pair IDs");
    }
    Tensors out={stable::new_empty(x,{edges}),stable::new_empty(x,{edges,D}),stable::new_empty(x,{edges,D,D})};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(f,out,D,kernel);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch(f,out,D,kernel,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("shifting_pairs(Tensor[] fields, int kernel) -> Tensor[]");m.impl("shifting_pairs",TORCH_BOX(&forward));
}
}
