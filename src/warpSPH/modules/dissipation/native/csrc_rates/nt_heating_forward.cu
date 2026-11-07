#include "nt_heating_products.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::dissipation {
void heating_gpu(const Tensors& t,const ConductionBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(HeatingRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
