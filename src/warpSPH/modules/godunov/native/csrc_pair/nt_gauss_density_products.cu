#include "nt_gauss_density_products.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::godunov {
void gaussian_gpu(const Tensors& t,const GaussianBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(GaussianRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
