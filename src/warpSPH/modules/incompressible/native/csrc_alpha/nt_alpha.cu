#include "nt_alpha.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::alpha_products {
void alpha_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Rows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
