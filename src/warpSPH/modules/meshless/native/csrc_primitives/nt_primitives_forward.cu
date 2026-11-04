#include "nt_primitives.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::meshless_primitives {
void gpu(const Tensors& f,const Tensors& out,int D,int mode,bool floor_pressure,double nngb,double ball) {
    const stable::accelerator::DeviceGuard guard(f[0].get_device_index());
    dispatch(f,out,D,mode,floor_pressure,nngb,ball,GpuLauncher{current_stream(f[0])});
}
}
