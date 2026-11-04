#include "nt_point.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::shock_point {
void forward_gpu(const Tensors& f,const Tensors& out,int D,double tiny){const stable::accelerator::DeviceGuard guard(f[0].get_device_index());dispatch(f,out,D,tiny,GpuLauncher{current_stream(f[0])});}
}
