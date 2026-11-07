#include "nt_inutsuka_products.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::godunov {
void inutsuka_gpu(const Tensors& t,const InutsukaBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(InutsukaRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
