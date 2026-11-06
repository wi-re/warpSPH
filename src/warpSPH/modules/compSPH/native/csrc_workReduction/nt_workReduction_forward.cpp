#include "nt_workReduction_products.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::work_reduction {
void gpu(const Tensors&,const Tensor&,int64_t);
Tensors prepare(const OptionalTensors& inputs,int64_t start) {
    STD_TORCH_CHECK(inputs.size()==6,"invalid work reduction tensor layout");
    Tensors t;for(const auto& v:inputs)t.push_back(v?*v:Tensor{});
    const auto& x=t[0];
    STD_TORCH_CHECK(x.dim()==2&&x.size(1)>=1&&x.size(1)<=3,"invalid velocity shape");
    STD_TORCH_CHECK((x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double)&&
        (x.device().is_cpu()||x.is_cuda()),"invalid work precision/device");
    tensor(x,x,x.scalar_type(),"velocity");tensor(t[1],x,x.scalar_type(),"work");
    STD_TORCH_CHECK(t[1].dim()==2&&t[1].size(1)==x.size(1),"invalid work shape");
    STD_TORCH_CHECK(t[2].dim()==1,"invalid counts shape");const auto n=t[2].size(0);
    vector(t[2],x,ScalarType::Int,n,"neighbor counts");
    for(int slot:{3,4}) {
        STD_TORCH_CHECK(t[slot].scalar_type()==ScalarType::Int||t[slot].scalar_type()==ScalarType::Long,"invalid CSR index type");
        tensor(t[slot],x,t[slot].scalar_type(),"CSR indices");
        STD_TORCH_CHECK(t[slot].dim()==1,"invalid CSR index shape");
    }
    STD_TORCH_CHECK(t[3].size(0)==n&&t[4].size(0)==t[1].size(0),"incompatible CSR/work shape");
    STD_TORCH_CHECK(start>=0&&start<=x.size(0)&&n<=x.size(0)-start,"invalid global row range");
    if(t[5].defined())vector(t[5],x,x.scalar_type(),x.size(0),"entropy");
    return t;
}
Tensor forward(const OptionalTensors& inputs,int64_t start) {
    const auto t=prepare(inputs,start);const auto& x=t[0];
    auto out=stable::new_empty(x,{t[2].size(0)});
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,out,start);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch<Serial>(t,out,start,CpuLauncher{});
    return out;
}
void product_gpu(const Tensors&,const ProductBuffers&,int64_t);
OptionalTensors product(const OptionalTensors& inputs,int64_t start,const std::optional<Tensor>& bar,
    const OptionalTensors& directions,int64_t mask,bool jvp,bool deterministic) {
    const auto t=prepare(inputs,start);const auto& x=t[0];
    STD_TORCH_CHECK(directions.size()==6&&(mask&~int64_t(35))==0,"invalid work product layout");
    ProductBuffers b{{},{},bar?*bar:Tensor{},Tensor{},mask,jvp,deterministic};
    if(bar)vector(*bar,x,x.scalar_type(),t[2].size(0),"work cotangent");
    if(jvp)b.output=stable::new_zeros(x,{t[2].size(0)});
    for(int k=0;k<6;++k) {
        b.directions.push_back(directions[k]?*directions[k]:Tensor{});
        if(directions[k]) {
            tensor(*directions[k],x,x.scalar_type(),"work tangent");
            STD_TORCH_CHECK(t[k].defined()&&directions[k]->sizes()==t[k].sizes(),"invalid work tangent shape");
        }
        if(mask&(int64_t(1)<<k)) {
            STD_TORCH_CHECK(t[k].defined(),"undefined work derivative input");
            b.gradients.push_back(stable::new_zeros(t[k],t[k].sizes()));
        }else b.gradients.push_back(Tensor{});
    }
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        product_gpu(t,b,start);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else product_dispatch(t,b,start,CpuLauncher{});
    OptionalTensors result;
    if(jvp)result.push_back(b.output);else for(const auto& g:b.gradients)result.push_back(g.defined()?std::optional<Tensor>(g):std::nullopt);
    return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("compatible_work_reduce(Tensor?[] inputs, int row_start) -> Tensor");
    m.impl("compatible_work_reduce",TORCH_BOX(&forward));
    m.def("compatible_work_reduce_product(Tensor?[] inputs, int row_start, Tensor? bar, Tensor?[] directions, int mask, bool jvp, bool deterministic) -> Tensor?[]");
    m.impl("compatible_work_reduce_product",TORCH_BOX(&product));
}
}
