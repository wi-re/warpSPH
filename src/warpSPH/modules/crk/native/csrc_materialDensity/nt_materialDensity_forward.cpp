#include "nt_materialDensity_products.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::material_density {
void gpu(const Tensors&,const Buffers&,int);
struct Prepared{Tensors geometry;Buffers fields;};
Prepared prepare(const OptionalTensors& geometry,const Tensors& fields,int64_t kernel,int64_t policy) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==6,"invalid material density tensor layout");
    STD_TORCH_CHECK(valid_kernel(kernel)&&(policy==1||policy==2),"invalid material density policy");
    Tensors inputs;for(const auto& t:geometry)inputs.push_back(t?*t:Tensor{});
    auto t=prepare_operator(inputs,12,9);
    const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    vector(fields[0],x,x.scalar_type(),n,"query masses");vector(fields[1],x,x.scalar_type(),nr,"reference volumes");
    vector(fields[2],x,x.scalar_type(),n,"CRK A");tensor(fields[3],x,x.scalar_type(),"CRK B");
    STD_TORCH_CHECK(fields[3].dim()==2&&fields[3].size(0)==n&&fields[3].size(1)==D,"invalid CRK B shape");
    vector(fields[4],x,ScalarType::Int,n,"query materials");vector(fields[5],x,ScalarType::Int,nr,"reference materials");
    return {t,{fields[0],fields[1],fields[2],fields[3],fields[4],fields[5],int(policy)}};
}
Tensor forward(const OptionalTensors& geometry,const Tensors& fields,int64_t kernel,int64_t policy) {
    auto prepared=prepare(geometry,fields,kernel,policy);auto& t=prepared.geometry;const auto& b=prepared.fields;const auto& x=t[QX];
    t[OUTPUT]=stable::new_empty(x,{x.size(0)});
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,kernel);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(Rows<Serial>{b},t,12,9,6,CpuLauncher{},kernel);
    return t[OUTPUT];
}
void product_gpu(const Tensors&,const Products&,int);
OptionalTensors product(const OptionalTensors& geometry,const Tensors& fields,int64_t kernel,int64_t policy,
        const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,bool jvp,bool deterministic) {
    auto prepared=prepare(geometry,fields,kernel,policy);const auto& t=prepared.geometry;const auto& x=t[QX];
    STD_TORCH_CHECK(directions.size()==Slots,"invalid material-density direction layout");
    constexpr int64_t float_mask=(int64_t(1)<<QX)|(int64_t(1)<<RX)|(int64_t(1)<<QH)|(int64_t(1)<<RH)|(int64_t(1)<<MASS)|
        (int64_t(1)<<LO)|(int64_t(1)<<HI)|(int64_t(15)<<OUTPUT);
    STD_TORCH_CHECK((mask&~float_mask)==0,"invalid material-density derivative mask");
    Products b{prepared.fields,bar?*bar:Tensor{},jvp?stable::new_zeros(x,{x.size(0)}):Tensor{}, {},{},mask,jvp,deterministic};
    if(bar)vector(*bar,x,x.scalar_type(),x.size(0),"density cotangent");
    for(int k=0;k<Slots;++k) {
        const auto& primal=k<OUTPUT?t[k]:fields[k-OUTPUT];
        b.directions.push_back(directions[k]?*directions[k]:Tensor{});
        if(directions[k]) {
            STD_TORCH_CHECK((float_mask&(int64_t(1)<<k))&&primal.defined(),"invalid material-density tangent slot");
            tensor(*directions[k],x,x.scalar_type(),"density tangent");
            STD_TORCH_CHECK(directions[k]->sizes()==primal.sizes(),"invalid density tangent shape");
        }
        b.gradients.push_back(mask&(int64_t(1)<<k)?stable::new_zeros(primal,primal.sizes()):Tensor{});
    }
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        product_gpu(t,b,kernel);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(ProductRows{b},t,12,9,6,CpuLauncher{},kernel);
    OptionalTensors result;
    if(jvp)result.push_back(b.output);else for(const auto& g:b.gradients)result.push_back(g.defined()?std::optional<Tensor>(g):std::nullopt);
    return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("crk_material_density(Tensor?[] geometry, Tensor[] fields, int kernel, int policy) -> Tensor");
    m.impl("crk_material_density",TORCH_BOX(&forward));
    m.def("crk_material_density_product(Tensor?[] geometry, Tensor[] fields, int kernel, int policy, Tensor? bar, Tensor?[] directions, int mask, bool jvp, bool deterministic) -> Tensor?[]");
    m.impl("crk_material_density_product",TORCH_BOX(&product));
}
}
