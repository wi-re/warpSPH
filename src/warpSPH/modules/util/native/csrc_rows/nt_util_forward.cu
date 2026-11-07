#include "nt_phi_products.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::util {
void phi_gpu(const Tensors& t,const PhiBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(PhiRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
void forward_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Rows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
