#include "nt_update.h"
#include "torch/validation.h"
#include "execution/cpu.h"

namespace sph_native::frontend::owen_update {
void gpu(const Tensors&, const Tensor&, double);
Tensor forward(const Tensors& f, double target) {
    STD_TORCH_CHECK(f.size() == 6, "Owen update requires six fields");
    const auto& h = f[1];
    STD_TORCH_CHECK(h.dim() == 1 && (h.scalar_type() == ScalarType::Float ||
        h.scalar_type() == ScalarType::Double), "invalid Owen support precision/shape");
    tensor(h,h,h.scalar_type(),"supports");
    STD_TORCH_CHECK(f[0].scalar_type() == ScalarType::Float ||
        f[0].scalar_type() == ScalarType::Double, "invalid Owen moment precision");
    vector(f[0],h,f[0].scalar_type(),h.numel(),"psiH");
    tensor(f[2],h,ScalarType::Double,"lookup knots");
    STD_TORCH_CHECK(f[2].dim() == 1 && f[2].numel() >= 2, "Owen lookup needs at least two knots");
    vector(f[3],h,ScalarType::Double,f[2].numel(),"lookup values");
    vector(f[4],h,h.scalar_type(),1,"minimum");
    vector(f[5],h,h.scalar_type(),1,"maximum");
    STD_TORCH_CHECK(std::isfinite(target) && target > 0., "invalid Owen target");
    auto out = stable::new_empty(h,{h.numel()});
    if (h.is_cuda()) {
#ifdef WITH_CUDA
        gpu(f,out,target);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else dispatch(f,out,target,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("owen_support_update(Tensor[] fields, float target) -> Tensor");
    m.impl("owen_support_update",TORCH_BOX(&forward));
}
}
