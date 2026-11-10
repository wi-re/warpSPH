#include "nt_inutsuka_products.h"
#include "execution/gpu.cuh"
#include "native/csrc/gradient_cast.h"
namespace sph_native::frontend::godunov {
void inutsuka_gpu(const Tensors& t,const InutsukaBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(InutsukaRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
OptionalTensors inutsuka_cast_gpu(const Tensors& work,const Tensors& flat,const std::vector<int64_t>& aliases){const stable::accelerator::DeviceGuard guard(flat[QX].get_device_index());return cast_gradients<InutsukaSlots>(work,flat,aliases,GpuLauncher{current_stream(flat[QX])});}
}
