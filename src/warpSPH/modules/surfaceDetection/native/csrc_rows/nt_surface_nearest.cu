#include "nt_surface_nearest.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::surface {
void nearest_gpu(const Tensors& t,const NearestBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(NearestRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
