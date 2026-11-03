#include "nt_workReduction.h"
#include "execution/gpu.cuh"
#include "execution/rowNeighborhood.cuh"
namespace sph_native::frontend::work_reduction {
struct Cooperative {
    template<class Op,class Traversal,class Launch>
    void operator()(int64_t n,Op op,Traversal csr,const Launch& launch)const {
        neighborhood::launch_cooperative_row<1>(n,op,csr,Loader{},launch);
    }
};
void gpu(const Tensors& t,const Tensor& out,int64_t start) {
    const stable::accelerator::DeviceGuard guard(t[0].get_device_index());
    dispatch<Cooperative>(t,out,start,CooperativeGpuLauncher<8>{current_stream(t[0])});
}
}
