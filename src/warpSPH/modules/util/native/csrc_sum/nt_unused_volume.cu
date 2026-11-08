#include "nt_unused_volume.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::sum {
void volume_gpu(const Tensors& t,const VolumeBuffers& b,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(VolumeRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},0);}
}
