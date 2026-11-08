#include "nt_raw.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::raw_shift {
void raw_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Rows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
