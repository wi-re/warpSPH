#include "nt_raw_heating_products.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::comp {
void raw_heating_gpu(const Tensors& t,const RawHeatingBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(RawHeatingRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
