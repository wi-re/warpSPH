#include "nt_accel_products.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::crk_force {
void forward_gpu(const Tensors&,const Buffers&,int,int);
struct Prepared {Tensors geometry,fields;Parameters parameters;};
Prepared prepare(const OptionalTensors& geometry,const OptionalTensors& fields,
        const std::vector<double>& parameters,const std::vector<int64_t>& flags,
        int64_t kernel,int64_t direction,int64_t mode,int64_t row_start,
        bool heating,bool retain,bool add,bool reduce) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT && fields.size()==FIELDS,"invalid CRK tensor layout");
    STD_TORCH_CHECK(parameters.size()==9 && flags.size()==11,"invalid CRK parameters");
    STD_TORCH_CHECK(valid_kernel(kernel),"invalid kernel");
    STD_TORCH_CHECK(mode==0 || mode==1,"invalid CRK execution mode");
    Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});
    auto t=prepare_pair_geometry(input,14,direction);
    Tensors v;for(const auto& value:fields)v.push_back(value?*value:Tensor{});
    const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    auto field=[&](int k,int64_t count,std::vector<int64_t> shape,bool optional=false) {
        if(optional&&!v[k].defined())return;
        tensor(v[k],x,x.scalar_type(),"CRK field");
        STD_TORCH_CHECK(v[k].dim()==int64_t(shape.size()+1)&&v[k].size(0)==count,"invalid CRK field shape");
        for(size_t d=0;d<shape.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==shape[d],"invalid CRK field axes");
    };
    for(auto k:{QM,QRHO,QVOL,QA})field(k,n,{});
    for(auto k:{RRHO,RVOL,RA})field(k,nr,{});
    for(auto k:{QB,QGA,QVEL})field(k,n,{D});
    for(auto k:{RB,RGA,RVEL})field(k,nr,{D});
    for(auto k:{QGB,QJAC})field(k,n,{D,D});
    for(auto k:{RGB,RJAC})field(k,nr,{D,D});
    for(auto k:{QCS,QALPHA,QP,QGAMMA})field(k,n,{},true);
    for(auto k:{RCS,RALPHA,RP,RGAMMA})field(k,nr,{},true);
    field(L,n,{D,D},true);
    if(mode==1) {
        STD_TORCH_CHECK(row_start>=0&&row_start<=nr&&n<=nr-row_start,"invalid CRK global row range");
        field(HALF,nr,{D});field(FINAL_HALF,nr,{D});field(DT,1,{});
        STD_TORCH_CHECK(v[QP].defined()&&v[RP].defined(),"work requires explicit pressures");
        if(!reduce)field(WORK,t[NEIGHBORS].numel(),{D});
    }
    Parameters p{parameters[0],parameters[1],parameters[2],parameters[3],parameters[4],parameters[5],parameters[6],parameters[7],
        bool(flags[0]),bool(flags[1]),bool(flags[2]),bool(flags[3]),bool(flags[4]),bool(flags[5]),bool(flags[6]),bool(flags[7]),int(flags[8]),
        int(mode),row_start,heating,retain,add,reduce,bool(flags[9])};
    p.normalization=parameters[8];p.explicit_pressure=bool(flags[10]);
    return {t,v,p};
}
Tensors allocate(const Tensors& t,const Parameters& p,bool zero) {
    const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);
    const auto pairs=p.retain&&p.mode==0?t[NEIGHBORS].numel():1;
    Tensors out{stable::new_empty(x,{n,D}),stable::new_empty(x,{pairs,D}),stable::new_empty(x,{pairs,D}),stable::new_empty(x,{n})};
    if(zero)for(auto& t:out)stable::zero_(t);
    return out;
}
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,
        const std::vector<double>& parameters,const std::vector<int64_t>& flags,
        int64_t kernel,int64_t direction,int64_t mode,int64_t row_start,
        bool heating,bool retain,bool add,bool reduce) {
    const auto prepared=prepare(geometry,fields,parameters,flags,kernel,direction,mode,row_start,heating,retain,add,reduce);
    const auto& t=prepared.geometry;
    Buffers b{prepared.fields,allocate(t,prepared.parameters,false),prepared.parameters};
    if(t[QX].is_cuda()) {
#ifdef WITH_CUDA
        forward_gpu(t,b,kernel,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else execute(Rows<Serial>{b},t,14,direction,6,CpuLauncher{},kernel);
    return b.outputs;
}
void product_gpu(const Tensors&,const ProductBuffers&,int,int);
OptionalTensors product(const OptionalTensors& geometry,const OptionalTensors& fields,
        const std::vector<double>& parameters,const std::vector<int64_t>& flags,
        int64_t kernel,int64_t direction,int64_t mode,int64_t row_start,
        bool heating,bool retain,bool add,bool reduce,
        const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,bool jvp,bool deterministic) {
    const auto prepared=prepare(geometry,fields,parameters,flags,kernel,direction,mode,row_start,heating,retain,add,reduce);
    const auto& t=prepared.geometry;const auto& x=t[QX];
    STD_TORCH_CHECK(bars.size()==4&&directions.size()==ProductSlots,"invalid CRK product tensor layout");
    ProductBuffers b{{prepared.fields,jvp?allocate(t,prepared.parameters,true):Tensors{},prepared.parameters},{},{},{},mask,jvp,deterministic};
    for(int k=0;k<4;++k) {
        b.bars.push_back(bars[k]?*bars[k]:Tensor{});
        if(b.bars.back().defined()) {
            tensor(b.bars.back(),x,x.scalar_type(),"CRK cotangent");
            STD_TORCH_CHECK(b.bars.back().sizes()==(k==3?std::vector<int64_t>{x.size(0)}:
                std::vector<int64_t>{k==0?x.size(0):(retain&&mode==0?t[NEIGHBORS].numel():1),x.size(1)}),"invalid CRK cotangent shape");
        }
    }
    for(int k=0;k<ProductSlots;++k) {
        const auto& primal=k<OUTPUT?t[k]:prepared.fields[k-OUTPUT];
        b.directions.push_back(directions[k]?*directions[k]:Tensor{});
        if(b.directions.back().defined()) {
            tensor(b.directions.back(),x,x.scalar_type(),"CRK tangent");
            STD_TORCH_CHECK(primal.defined()&&b.directions.back().sizes()==primal.sizes(),"invalid CRK tangent shape");
        }
        if(mask&(int64_t(1)<<k)) {
            STD_TORCH_CHECK(primal.defined()&&primal.scalar_type()==x.scalar_type(),"invalid CRK derivative slot");
            auto g=stable::empty_like(primal);stable::zero_(g);b.gradients.push_back(g);
        } else b.gradients.push_back(Tensor{});
    }
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        product_gpu(t,b,kernel,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else execute(ProductRows{b},t,14,direction,6,CpuLauncher{},kernel);
    OptionalTensors result;for(const auto& value:jvp?b.primal.outputs:b.gradients)result.push_back(value.defined()?std::optional<Tensor>(value):std::nullopt);return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("crk_force(Tensor?[] geometry, Tensor?[] fields, float[] parameters, int[] flags, int kernel, int direction, int mode, int row_start, bool heating, bool retain, bool add, bool reduce) -> Tensor[]");
    m.impl("crk_force",TORCH_BOX(&forward));
    m.def("crk_force_product(Tensor?[] geometry, Tensor?[] fields, float[] parameters, int[] flags, int kernel, int direction, int mode, int row_start, bool heating, bool retain, bool add, bool reduce, Tensor?[] bars, Tensor?[] directions, int mask, bool jvp, bool deterministic) -> Tensor?[]");
    m.impl("crk_force_product",TORCH_BOX(&product));
}
} // namespace sph_native::frontend::crk_force
