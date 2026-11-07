#include "nt_comp_products.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::comp {
void products_gpu(const Tensors& t,const ForceBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(ForceRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
