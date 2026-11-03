#include "nt_materialDensity.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::material_density {
void gpu(const Tensors&,const Buffers&,int);
Tensor forward(const OptionalTensors& geometry,const Tensors& fields,int64_t kernel,int64_t policy) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==6,"invalid material density tensor layout");
    STD_TORCH_CHECK(valid_kernel(kernel)&&(policy==1||policy==2),"invalid material density policy");
    Tensors inputs;for(const auto& t:geometry)inputs.push_back(t?*t:Tensor{});
    auto t=prepare_operator(inputs,12,9);
    const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    vector(fields[0],x,x.scalar_type(),n,"query masses");vector(fields[1],x,x.scalar_type(),nr,"reference volumes");
    vector(fields[2],x,x.scalar_type(),n,"CRK A");tensor(fields[3],x,x.scalar_type(),"CRK B");
    STD_TORCH_CHECK(fields[3].dim()==2&&fields[3].size(0)==n&&fields[3].size(1)==D,"invalid CRK B shape");
    vector(fields[4],x,ScalarType::Int,n,"query materials");vector(fields[5],x,ScalarType::Int,nr,"reference materials");
    t[OUTPUT]=stable::new_empty(x,{n});
    Buffers b{fields[0],fields[1],fields[2],fields[3],fields[4],fields[5],int(policy)};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,kernel);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(Rows<Serial>{b},t,12,9,6,CpuLauncher{},kernel);
    return t[OUTPUT];
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("crk_material_density(Tensor?[] geometry, Tensor[] fields, int kernel, int policy) -> Tensor");
    m.impl("crk_material_density",TORCH_BOX(&forward));
}
}
