#include "nt_perSide.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::per_side {
void gpu(const Tensors&,const Buffers&,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t direction,int64_t start) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==8&&valid_kernel(kernel),"invalid per-side layout/kernel");
    Tensors input;for(const auto& v:geometry)input.push_back(v?*v:Tensor{});
    auto t=prepare_operator(input,15,direction);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    STD_TORCH_CHECK(start>=0&&start<=nr&&n<=nr-start,"invalid per-side global row range");
    Tensors f;for(const auto& v:fields)f.push_back(v?*v:Tensor{});
    for(int k=0;k<8;++k) {
        if(k>=6&&!f[k].defined())continue;
        const auto count=k%2==0?n:nr;
        tensor(f[k],x,x.scalar_type(),"per-side field");
        STD_TORCH_CHECK(f[k].dim()==(k==2||k==3?2:1)&&f[k].size(0)==count,"invalid per-side field shape");
        if(k==2||k==3)STD_TORCH_CHECK(f[k].size(1)==D,"invalid velocity axis");
    }
    Buffers b{f,{stable::new_empty(x,{n,D}),stable::new_empty(x,{n})},start};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,kernel,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(Rows<Serial>{b},t,15,direction,6,CpuLauncher{},kernel);
    return b.outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("per_side_pressure(Tensor?[] geometry, Tensor?[] fields, int kernel, int direction, int row_start) -> Tensor[]");
    m.impl("per_side_pressure",TORCH_BOX(&forward));
}
}
