#include "nt_update.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::owen_update {
void gpu(const Tensors& f,const Tensor& out,double target) {
    const stable::accelerator::DeviceGuard guard(out.get_device_index());
    dispatch(f,out,target,GpuLauncher{current_stream(out)});
}
void vjp_gpu(const Tensors& f,const Tensor& bar,const Tensors& out) {
    const stable::accelerator::DeviceGuard guard(f[1].get_device_index());
    vjp_dispatch(f,bar,out,GpuLauncher{current_stream(f[1])});
}
void jvp_gpu(const Tensors& f,const OptionalTensors& d,const Tensor& out) {
    const stable::accelerator::DeviceGuard guard(out.get_device_index());
    jvp_dispatch(f,d,out,GpuLauncher{current_stream(out)});
}
}
