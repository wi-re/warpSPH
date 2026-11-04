#include "nt_tables.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::support_tables {
void gpu(const Tensors& out,int D,int mode,int kernel,double minimum,double maximum) {
    const stable::accelerator::DeviceGuard guard(out[0].get_device_index());
    dispatch(out,D,mode,kernel,minimum,maximum,GpuLauncher{current_stream(out[0])});
}
}
