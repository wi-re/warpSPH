#include "nt_support_products.h"
#include "native/csrc/grid.cuh"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::support {
using Cooperative=grid::Cooperative;
void products_gpu(const Tensors& t,const ProductBuffers& b,int kernel,int support,int direction) {
    const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());
    execute(ProductRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);
}
void gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction) {
    const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());
    execute(Rows<Cooperative>{b},t,support,direction,6,CooperativeGpuLauncher<8>{current_stream(t[QX])},kernel);
}
}
