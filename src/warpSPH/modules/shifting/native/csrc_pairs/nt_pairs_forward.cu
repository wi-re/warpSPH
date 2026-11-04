#include "nt_pairs.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::shift_pairs {
void gpu(const Tensors& f,const Tensors& out,int D,int kernel) {
    const stable::accelerator::DeviceGuard guard(f[0].get_device_index());
    dispatch(f,out,D,kernel,GpuLauncher{current_stream(f[0])});
}
}
