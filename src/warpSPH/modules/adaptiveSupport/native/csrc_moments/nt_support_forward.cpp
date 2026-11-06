#include "nt_support_products.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::support {
void gpu(const Tensors&,const Buffers&,int,int,int);
Tensors prepare(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t mode,bool weighted,bool tabulated,double step,double normalization,int64_t kernel,int64_t support,int64_t direction,const Tensors& grid,double width,int64_t radius,Buffers& b) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==6,"invalid support tensor layout");
    STD_TORCH_CHECK((mode==0||mode==1)&&valid_kernel(kernel),"invalid support operation/kernel");
    STD_TORCH_CHECK(step>0&&std::isfinite(step)&&normalization>0&&std::isfinite(normalization),"invalid support scale");
    Tensors flat;for(const auto& t:geometry)flat.push_back(t?*t:Tensor{});
    auto t=grid::prepare(flat,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0);
    for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});
    if(mode==0||weighted) {
        vector(t[MASS],x,x.scalar_type(),nr,"reference masses");
        vector(b.fields[1],x,x.scalar_type(),n,"query density");
    }
    if(weighted) {
        vector(b.fields[0],x,x.scalar_type(),n,"query masses");vector(b.fields[2],x,x.scalar_type(),nr,"reference density");
        vector(b.fields[3],x,ScalarType::Int,n,"query materials");vector(b.fields[4],x,ScalarType::Int,nr,"reference materials");
    }
    if(tabulated) {
        tensor(b.fields[5],x,x.scalar_type(),"gradient coefficients");
        STD_TORCH_CHECK(b.fields[5].dim()==1&&b.fields[5].numel()>=3&&b.fields[5].numel()%3==0,"invalid gradient table");
    }
    b.grid=grid;b.width=width;b.radius=radius;
    b.mode=mode;b.weighted=weighted;b.tabulated=tabulated;b.step=step;b.normalization=normalization;
    return t;
}
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t mode,bool weighted,bool tabulated,double step,double normalization,int64_t kernel,int64_t support,int64_t direction,const Tensors& grid,double width,int64_t radius,bool cache) {
    Buffers b{};const auto t=prepare(geometry,fields,mode,weighted,tabulated,step,normalization,kernel,support,direction,grid,width,radius,b);
    const auto& x=t[QX];const auto n=x.size(0);
    STD_TORCH_CHECK(!cache||mode==1,"only Owen moments have an AD sum cache");
    b.outputs={stable::new_empty(x,{n})};if(mode==1)b.outputs.push_back(stable::new_empty(x,{n}));
    if(cache){b.outputs.push_back(stable::new_empty(x,{n}));b.outputs.push_back(stable::new_empty(x,{n}));}
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,kernel,support,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);
    return b.outputs;
}
void products_gpu(const Tensors&,const ProductBuffers&,int,int,int);
OptionalTensors product(const OptionalTensors& geometry,const OptionalTensors& fields,
    const Tensors& cache,const OptionalTensors& bars,const OptionalTensors& directions,
    int64_t mask,bool jvp,bool deterministic,bool weighted,bool tabulated,double step,
    double normalization,int64_t kernel,int64_t support,int64_t direction,
    const Tensors& grid,double width,int64_t radius,int64_t mode) {
    ProductBuffers b{};const auto t=prepare(geometry,fields,mode,weighted,tabulated,step,normalization,kernel,support,direction,grid,width,radius,b.primal);
    const auto& x=t[QX];const auto n=x.size(0);
    STD_TORCH_CHECK(cache.size()==2&&bars.size()==2&&directions.size()==ProductSlots,"invalid Owen product layout");
    STD_TORCH_CHECK(mode==1||(!weighted&&!tabulated),"omega does not use material/table options");
    const int64_t base=(int64_t(1)<<QX)|(int64_t(1)<<RX)|(int64_t(1)<<QH)|(int64_t(1)<<RH)
        |(int64_t(1)<<LO)|(int64_t(1)<<HI);
    const int64_t legal=base|(mode==0?((int64_t(1)<<MASS)|(int64_t(1)<<(OUTPUT+1))):
        ((weighted?((int64_t(1)<<MASS)|(int64_t(7)<<OUTPUT)):0)
         |(tabulated?(int64_t(1)<<(OUTPUT+5)):0)));
    STD_TORCH_CHECK((mask&~legal)==0,"invalid Owen gradient mask");
    b.mask=mask;b.jvp=jvp;b.deterministic=deterministic;b.cache=cache;
    for(int k=0;k<2;++k){vector(cache[k],x,x.scalar_type(),n,"moment sum cache");
        b.bars.push_back(bars[k]?*bars[k]:Tensor{});
        if(bars[k])vector(*bars[k],x,x.scalar_type(),n,"moment cotangent");}
    Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());
    OptionalTensors result;
    for(int k=0;k<ProductSlots;++k) {
        b.gradients.push_back(Tensor{});b.tangents.push_back(directions[k]?*directions[k]:Tensor{});
        if(directions[k]){
            STD_TORCH_CHECK((legal&(int64_t(1)<<k))&&flat[k].defined(),"tangent for unused/discrete Owen input");
            tensor(*directions[k],x,x.scalar_type(),"Owen tangent");
            STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid Owen tangent shape");
        }
        if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());
        result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
    }
    if(jvp)b.primal.outputs={stable::new_zeros(x,{n}),stable::new_zeros(x,{n})};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        products_gpu(t,b,kernel,support,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(ProductRows{b},t,support,direction,6,CpuLauncher{},kernel);
    if(jvp)return {b.primal.outputs[0],b.primal.outputs[1]};
    return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("support_moments(Tensor?[] geometry, Tensor?[] fields, int mode, bool weighted, bool tabulated, float step, float normalization, int kernel, int support, int direction, Tensor[] grid, float width, int radius, bool cache=False) -> Tensor[]");
    m.impl("support_moments",TORCH_BOX(&forward));
    m.def("support_moment_product(Tensor?[] geometry, Tensor?[] fields, Tensor[] cache, Tensor?[] bars, Tensor?[] directions, int mask, bool jvp, bool deterministic, bool weighted, bool tabulated, float step, float normalization, int kernel, int support, int direction, Tensor[] grid, float width, int radius, int mode=1) -> Tensor?[]");
    m.impl("support_moment_product",TORCH_BOX(&product));
}
}
