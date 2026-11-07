#include "nt_surface_bare.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::surface {
void bare_gpu(const Tensors& t,const BareBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(BareRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
