#include "nt_updates.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::delta_updates {
void gpu(const Tensors& f,const Tensor& kinds,const Tensor& keep,const Tensors& out,int mode) {
    const stable::accelerator::DeviceGuard guard(f[0].get_device_index());
    dispatch(f,kinds,keep,out,mode,GpuLauncher{current_stream(f[0])});
}
}
