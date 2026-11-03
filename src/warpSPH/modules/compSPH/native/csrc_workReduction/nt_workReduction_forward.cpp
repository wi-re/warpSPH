#include "nt_workReduction.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::work_reduction {
void gpu(const Tensors&,const Tensor&,int64_t);
Tensor forward(const OptionalTensors& inputs,int64_t start) {
    STD_TORCH_CHECK(inputs.size()==6,"invalid work reduction tensor layout");
    Tensors t;for(const auto& v:inputs)t.push_back(v?*v:Tensor{});
    const auto& x=t[0];
    STD_TORCH_CHECK(x.dim()==2&&x.size(1)>=1&&x.size(1)<=3,"invalid velocity shape");
    STD_TORCH_CHECK((x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double)&&
        (x.device().is_cpu()||x.is_cuda()),"invalid work precision/device");
    tensor(x,x,x.scalar_type(),"velocity");tensor(t[1],x,x.scalar_type(),"work");
    STD_TORCH_CHECK(t[1].dim()==2&&t[1].size(1)==x.size(1),"invalid work shape");
    STD_TORCH_CHECK(t[2].dim()==1,"invalid counts shape");const auto n=t[2].size(0);
    vector(t[2],x,ScalarType::Int,n,"neighbor counts");
    for(int slot:{3,4}) {
        STD_TORCH_CHECK(t[slot].scalar_type()==ScalarType::Int||t[slot].scalar_type()==ScalarType::Long,"invalid CSR index type");
        tensor(t[slot],x,t[slot].scalar_type(),"CSR indices");
        STD_TORCH_CHECK(t[slot].dim()==1,"invalid CSR index shape");
    }
    STD_TORCH_CHECK(t[3].size(0)==n&&t[4].size(0)==t[1].size(0),"incompatible CSR/work shape");
    STD_TORCH_CHECK(start>=0&&start<=x.size(0)&&n<=x.size(0)-start,"invalid global row range");
    if(t[5].defined())vector(t[5],x,x.scalar_type(),x.size(0),"entropy");
    auto out=stable::new_empty(x,{n});
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,out,start);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch<Serial>(t,out,start,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("compatible_work_reduce(Tensor?[] inputs, int row_start) -> Tensor");
    m.impl("compatible_work_reduce",TORCH_BOX(&forward));
}
}
