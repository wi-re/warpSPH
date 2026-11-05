#include "nt_update.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::owen_update {
void gpu(const Tensors& f, const Tensor& out, double target) {
    const stable::accelerator::DeviceGuard guard(out.get_device_index());
    dispatch(f,out,target,GpuLauncher{current_stream(out)});
}
}
