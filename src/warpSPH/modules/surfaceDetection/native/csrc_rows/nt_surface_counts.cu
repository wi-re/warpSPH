#include "nt_surface_counts.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::surface {
void counts_gpu(const Tensors& t,const CountBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(CountRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
