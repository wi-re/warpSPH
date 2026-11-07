#include "nt_conduction_products.h"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::dissipation {
struct Cooperative{template<class Op,class Load,class T,int D,class Launch>void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const{neighborhood::launch_cooperative_csr(n,op,loader,a,launch);}};
void forward_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(Rows<Cooperative>{b},t,support,direction,6,CooperativeGpuLauncher<32>{current_stream(t[QX])},kernel);}
void conduction_gpu(const Tensors& t,const ConductionBuffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());if(b.primal.p.mode==0)execute(ViscosityRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);else execute(ConductionRows{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
