#include "nt_gsph_products.h"
#include "native/csrc/gradient_cast.h"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
#include "native/csrc/grid.cuh"
namespace sph_native::frontend::godunov {
using Cooperative=grid::Cooperative;
void forward_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Rows<Cooperative>{b},t,support,direction,6,CooperativeGpuLauncher<32>{current_stream(t[QX])},kernel);}
void gsph_gpu(const Tensors& t,const GsphBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(GsphRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
OptionalTensors gsph_cast_gpu(const Tensors& work,const Tensors& flat,const std::vector<int64_t>& aliases){const stable::accelerator::DeviceGuard guard(flat[QX].get_device_index());return cast_gradients<GsphSlots>(work,flat,aliases,GpuLauncher{current_stream(flat[QX])});}
}
