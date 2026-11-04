#include "nt_liu.h"
#include "native/csrc/grid.cuh"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::liu {
using Cooperative=grid::Cooperative;
void forward_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Rows<Cooperative>{b},t,support,direction,6,CooperativeGpuLauncher<32>{current_stream(t[QX])},kernel);}
}
