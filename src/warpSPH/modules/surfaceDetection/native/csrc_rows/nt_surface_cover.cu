#include "nt_surface_cover.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::surface {
void cover_gpu(const Tensors& t,const CoverBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(CoverRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
