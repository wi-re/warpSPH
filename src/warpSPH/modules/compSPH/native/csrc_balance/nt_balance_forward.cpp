#include "nt_balance.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::balance {
void gpu(const Tensors&,const Buffers&,int);
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t direction,int64_t scheme) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS,"invalid balance tensor layout");
    STD_TORCH_CHECK(scheme>=0&&scheme<=5,"invalid energy scheme");
    Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});
    auto t=prepare_operator(input,14,direction);
    Tensors f;for(const auto& v:fields)f.push_back(v?*v:Tensor{});
    const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1),edges=t[NEIGHBORS].numel();
    for(int k:{QM,QRHO,QU,QP})vector(f[k],x,x.scalar_type(),n,"query field");
    for(int k:{RRHO,RU,RP})vector(f[k],x,x.scalar_type(),nr,"reference field");
    for(int k:{DT,GAMMA})vector(f[k],x,x.scalar_type(),1,"scalar parameter");
    for(int k:{QV,RV,AP,AV}) {
        tensor(f[k],x,x.scalar_type(),"vector field");
        const auto count=k==QV?n:k==RV?nr:edges;
        STD_TORCH_CHECK(f[k].dim()==2&&f[k].size(0)==count&&f[k].size(1)==D,"invalid vector field shape");
    }
    if(f[QG].defined())vector(f[QG],x,x.scalar_type(),n,"query gamma");
    if(f[RG].defined())vector(f[RG],x,x.scalar_type(),nr,"reference gamma");
    Buffers b{f,stable::new_empty(x,{edges}),int(scheme)};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else execute(Rows<Serial>{b},t,14,direction,6,CpuLauncher{});
    return b.output;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("compatible_balance(Tensor?[] geometry, Tensor?[] fields, int direction, int scheme) -> Tensor");
    m.impl("compatible_balance",TORCH_BOX(&forward));
}
}
