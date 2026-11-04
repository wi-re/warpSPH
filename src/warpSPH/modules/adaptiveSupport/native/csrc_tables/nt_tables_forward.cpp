#include "nt_tables.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::support_tables {
void gpu(const Tensors&,int,int,int,double,double);
Tensors forward(const Tensor& example,int64_t n,int64_t D,int64_t mode,int64_t kernel,double minimum,double maximum) {
    tensor(example,example,example.scalar_type(),"table exemplar");
    STD_TORCH_CHECK((example.scalar_type()==ScalarType::Float||example.scalar_type()==ScalarType::Double)&&(example.device().is_cpu()||example.is_cuda()),"invalid sampling precision/device");
    STD_TORCH_CHECK(n>=2&&D>=1&&D<=3&&(mode==0||mode==1)&&valid_kernel(kernel),"invalid kernel sampling request");
    STD_TORCH_CHECK(mode==0||(minimum>0&&maximum>=minimum&&std::isfinite(minimum)&&std::isfinite(maximum)),"invalid sampling range");
    Tensors out;for(int k=0;k<(mode==0?1:5);++k)out.push_back(stable::new_empty(example,{n}));
    if(example.is_cuda()) {
#ifdef WITH_CUDA
        gpu(out,D,mode,kernel,minimum,maximum);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch(out,D,mode,kernel,minimum,maximum,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("support_samples(Tensor example, int n, int dimension, int mode, int kernel, float minimum, float maximum) -> Tensor[]");
    m.impl("support_samples",TORCH_BOX(&forward));
}
}
