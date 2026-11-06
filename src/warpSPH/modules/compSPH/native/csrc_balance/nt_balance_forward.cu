#include "nt_balance_products.h"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::balance {
struct Cooperative {
    template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const {
        neighborhood::launch_cooperative_csr(n,op,loader,a,launch);
    }
};
void gpu(const Tensors& t,const Buffers& b,int direction) {
    const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());
    execute(Rows<Cooperative>{b},t,14,direction,6,CooperativeGpuLauncher<8>{current_stream(t[QX])});
}
void product_gpu(const Tensors& t,const ProductBuffers& b,int direction) {
    const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());
    execute(ProductRows{b},t,14,direction,6,GpuLauncher{current_stream(t[QX])});
}

}
