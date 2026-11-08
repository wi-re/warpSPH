#include "nt_surface_dilate.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::surface {
void dilate_gpu(const Tensors& t,const DilateBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(DilateRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
