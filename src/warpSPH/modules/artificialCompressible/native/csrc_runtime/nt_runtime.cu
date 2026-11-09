#include "nt_runtime.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::ac_runtime {
void arithmetic_gpu(const Tensors& input,const std::vector<double>& c,int mode,const Tensor& out){
    const stable::accelerator::DeviceGuard guard(out.get_device_index());const auto launch=GpuLauncher{current_stream(out)};
    if(out.scalar_type()==ScalarType::Float)arithmetic_typed<float>(input,c,mode,out,launch);
    else arithmetic_typed<double>(input,c,mode,out,launch);
}
template<class T>__global__ void select_warps(int64_t n,Selection<T> op){
    const int lane=threadIdx.x&31;const int64_t row=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if(row>=n)return;
    const int64_t begin=op.offsets[row];const int count=op.counts[row];int accepted=0;
    for(int64_t chunk=0;chunk<count;chunk+=32){
        const int64_t at=chunk+lane;const int64_t j=at<count?op.neighbors[begin+at]:0;
        const bool keep=at<count&&op.keep(row,j);const unsigned mask=__ballot_sync(0xffffffff,keep);
        const int rank=__popc(mask&((1u<<lane)-1));if(keep)op.out_neighbors.set(begin+accepted+rank,j);
        accepted+=__popc(mask);
    }
    if(lane==0)op.out_counts[row]=accepted;
}
void select_gpu(const Tensors& t,bool cells){
    const stable::accelerator::DeviceGuard guard(t[0].get_device_index());const int64_t n=t[0].size(0);if(!n)return;
    const int blocks=int((n+3)/4);const auto stream=current_stream(t[0]);
    if(t[0].scalar_type()==ScalarType::Float)select_warps<<<blocks,128,0,stream>>>(n,selection<float>(t,cells));
    else select_warps<<<blocks,128,0,stream>>>(n,selection<double>(t,cells));
    const auto error=cudaGetLastError();if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));
}
}
