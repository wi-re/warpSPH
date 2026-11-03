#include "nt_terms.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::crk_terms {
void gpu(const Tensors& t,const Tensors& out) {
    const stable::accelerator::DeviceGuard guard(t[0].get_device_index());
    dispatch(t,out,GpuLauncher{current_stream(t[0])});
}
}
