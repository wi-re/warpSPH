#include "nt_balance_products.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::balance {
void gpu(const Tensors&,const Buffers&,int);
struct Prepared{Tensors geometry,fields;int scheme;};
Prepared prepare(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t direction,int64_t scheme) {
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
    return {t,f,int(scheme)};
}
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t direction,int64_t scheme) {
    const auto prepared=prepare(geometry,fields,direction,scheme);const auto& t=prepared.geometry;
    const auto& x=t[QX];Buffers b{prepared.fields,stable::new_empty(x,{t[NEIGHBORS].numel()}),prepared.scheme};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else execute(Rows<Serial>{b},t,14,direction,6,CpuLauncher{});
    return b.output;
}
void product_gpu(const Tensors&,const ProductBuffers&,int);
OptionalTensors product(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t direction,int64_t scheme,
    const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,bool jvp,bool deterministic) {
    const auto p=prepare(geometry,fields,direction,scheme);const auto& t=p.geometry;const auto& x=t[QX];
    STD_TORCH_CHECK(directions.size()==ProductSlots,"invalid balance product layout");
    ProductBuffers b{{p.fields,Tensor{},p.scheme},bar?*bar:Tensor{}, {},{},mask,jvp,deterministic};
    if(bar)vector(*bar,x,x.scalar_type(),t[NEIGHBORS].numel(),"balance cotangent");
    if(jvp)b.primal.output=stable::new_zeros(x,{t[NEIGHBORS].numel()});
    for(int k=0;k<ProductSlots;++k) {
        const auto& primal=k<OUTPUT?t[k]:p.fields[k-OUTPUT];
        b.directions.push_back(directions[k]?*directions[k]:Tensor{});
        if(directions[k]) {
            tensor(*directions[k],x,x.scalar_type(),"balance tangent");
            STD_TORCH_CHECK(primal.defined()&&directions[k]->sizes()==primal.sizes(),"invalid balance tangent shape");
        }
        if(mask&(int64_t(1)<<k)) {
            STD_TORCH_CHECK(primal.defined()&&primal.scalar_type()==x.scalar_type(),"invalid balance derivative slot");
            b.gradients.push_back(stable::new_zeros(primal,primal.sizes()));
        } else b.gradients.push_back(Tensor{});
    }
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        product_gpu(t,b,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else execute(ProductRows{b},t,14,direction,6,CpuLauncher{});
    OptionalTensors result;
    if(jvp)result.push_back(b.primal.output);
    else for(const auto& g:b.gradients)result.push_back(g.defined()?std::optional<Tensor>(g):std::nullopt);
    return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("compatible_balance(Tensor?[] geometry, Tensor?[] fields, int direction, int scheme) -> Tensor");
    m.impl("compatible_balance",TORCH_BOX(&forward));
    m.def("compatible_balance_product(Tensor?[] geometry, Tensor?[] fields, int direction, int scheme, Tensor? bar, Tensor?[] directions, int mask, bool jvp, bool deterministic) -> Tensor?[]");
    m.impl("compatible_balance_product",TORCH_BOX(&product));
}
}
