#include "nt_update.h"
#include "torch/validation.h"
#include "execution/cpu.h"

namespace sph_native::frontend::owen_update {
void gpu(const Tensors&,const Tensor&,double);
void vjp_gpu(const Tensors&,const Tensor&,const Tensors&);
void jvp_gpu(const Tensors&,const OptionalTensors&,const Tensor&);
void validate(const Tensors& f,bool device_target) {
    STD_TORCH_CHECK(f.size()==(device_target?7:6),"invalid Owen field count");
    const auto& h=f[1];
    STD_TORCH_CHECK(h.dim()==1&&(h.scalar_type()==ScalarType::Float||
        h.scalar_type()==ScalarType::Double),"invalid Owen support precision/shape");
    STD_TORCH_CHECK(h.device().is_cpu()||h.is_cuda(),"Owen requires CPU/CUDA/HIP tensors");
    tensor(h,h,h.scalar_type(),"supports");
    STD_TORCH_CHECK(f[0].scalar_type()==ScalarType::Float||
        f[0].scalar_type()==ScalarType::Double,"invalid Owen moment precision");
    vector(f[0],h,f[0].scalar_type(),h.numel(),"psiH");
    tensor(f[2],h,ScalarType::Double,"lookup knots");
    STD_TORCH_CHECK(f[2].dim()==1&&f[2].numel()>=2,"Owen lookup needs at least two knots");
    vector(f[3],h,ScalarType::Double,f[2].numel(),"lookup values");
    vector(f[4],h,h.scalar_type(),1,"minimum");
    vector(f[5],h,h.scalar_type(),1,"maximum");
    if(device_target)vector(f[6],h,h.scalar_type(),1,"target");
}
Tensor primal(const Tensors& f,double target,bool device_target) {
    validate(f,device_target);
    auto out=stable::new_empty(f[1],{f[1].numel()});
    if(out.is_cuda()) {
#ifdef WITH_CUDA
        gpu(f,out,target);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch(f,out,target,CpuLauncher{});
    return out;
}
Tensor forward(const Tensors& f,double target){return primal(f,target,false);}
Tensor tensor_forward(const Tensors& f){return primal(f,0.,true);}
Tensors vjp(const Tensors& f,const Tensor& bar) {
    validate(f,true);
    vector(bar,f[1],f[1].scalar_type(),f[1].numel(),"cotangent");
    Tensors out{stable::new_empty(f[2],{f[1].numel(),9}),
                stable::new_empty(f[1],{f[1].numel()},ScalarType::Long)};
    if(f[1].is_cuda()) {
#ifdef WITH_CUDA
        vjp_gpu(f,bar,out);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else vjp_dispatch(f,bar,out,CpuLauncher{});
    return out;
}
Tensor jvp(const Tensors& f,const OptionalTensors& d) {
    validate(f,true);
    STD_TORCH_CHECK(d.size()==7,"Owen JVP requires seven tangent slots");
    for(int k=0;k<7;++k)if(d[k]) {
        tensor(*d[k],f[k],f[k].scalar_type(),"tangent");
        STD_TORCH_CHECK(d[k]->sizes()==f[k].sizes(),"Owen tangent shape differs from primal");
    }
    auto out=stable::new_empty(f[1],{f[1].numel()});
    if(f[1].is_cuda()) {
#ifdef WITH_CUDA
        jvp_gpu(f,d,out);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else jvp_dispatch(f,d,out,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("owen_support_update(Tensor[] fields, float target) -> Tensor");
    m.impl("owen_support_update",TORCH_BOX(&forward));
    m.def("owen_support_update_tensor(Tensor[] fields) -> Tensor");
    m.impl("owen_support_update_tensor",TORCH_BOX(&tensor_forward));
    m.def("owen_support_vjp(Tensor[] fields, Tensor cotangent) -> Tensor[]");
    m.impl("owen_support_vjp",TORCH_BOX(&vjp));
    m.def("owen_support_jvp(Tensor[] fields, Tensor?[] tangents) -> Tensor");
    m.impl("owen_support_jvp",TORCH_BOX(&jvp));
}
}
