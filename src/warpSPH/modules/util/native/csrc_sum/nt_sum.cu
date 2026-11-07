#include "nt_sum.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::sum {
void run_gpu(const Tensors&t,const Buffers&b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());const GpuLauncher launch{current_stream(t[QX])};execute(Masks{b},t,support,direction,6,launch,kernel);field_dispatch(t,b,launch);}
void zero_gpu(const Tensors&t,const ZeroBuffers&b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Zeros{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
