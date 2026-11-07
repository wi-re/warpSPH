#include "nt_work_products.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::comp {
void work_gpu(const Tensors& t,const WorkBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(WorkRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
