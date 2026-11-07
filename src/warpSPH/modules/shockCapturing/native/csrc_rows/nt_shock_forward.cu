#include "nt_entropy.h"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::shock {
// Maxima keep the original strict first-winner/NaN and empty-row policy.
// The weighted neighbour mean also retains its documented row summation order.
struct GpuRows{template<int Mode,class Op,class Load,class T,int D,class Launch>void run(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{if constexpr(Mode==0||Mode==3)neighborhood::launch_cooperative_csr(n,op,loader,a,CooperativeGpuLauncher<32>{launch.stream});else neighborhood::launch_serial_csr(n,op,loader,a,launch);}};
void forward_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Rows<GpuRows>{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
void signal_gpu(const Tensors& t,const SignalBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(SignalRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
void entropy_gpu(const Tensors& t,const EntropyBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(EntropyRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
