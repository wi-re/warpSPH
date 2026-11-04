#include "nt_layout.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::layout {
void gpu(const Tensors& f,Tensor& out,int bits){const stable::accelerator::DeviceGuard guard(f[0].get_device_index());dispatch(f,out,bits,GpuLauncher{current_stream(f[0])});}
}
