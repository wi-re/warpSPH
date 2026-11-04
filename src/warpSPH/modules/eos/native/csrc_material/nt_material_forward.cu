#include "nt_material.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::eos {
void gpu(const Tensors& f,const Tensors& out,int source){const stable::accelerator::DeviceGuard guard(f[0].get_device_index());dispatch(f,out,source,GpuLauncher{current_stream(f[0])});}
}
