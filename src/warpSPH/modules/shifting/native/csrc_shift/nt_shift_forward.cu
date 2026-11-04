#include "nt_shift.h"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::shift {
struct Cooperative {template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const {
        neighborhood::launch_cooperative_csr(n,op,loader,a,launch);
    }
};
void gpu(const Tensors& t,const Buffers& b,int mode,int kernel,int support,int direction) {
    const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());
    dispatch<Cooperative>(t,b,mode,kernel,support,direction,CooperativeGpuLauncher<8>{current_stream(t[QX])});
}
}
