#include "nt_density_products.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::delta {
void gpu(const Tensors&,const Buffers&,int,int,int);
Tensors prepare(const OptionalTensors& geometry,const OptionalTensors& fields,const std::optional<Tensor>& mask,
        const std::vector<double>& parameters,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,Buffers& b,const Tensors& grid={},double width=0,int64_t radius=0) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&parameters.size()==5&&flags.size()==7,"invalid delta operator layout");
    STD_TORCH_CHECK(valid_kernel(kernel),"invalid kernel");
    const int mode=flags[0],scheme=flags[1];
    STD_TORCH_CHECK(mode>=0&&mode<=2&&(mode==1||(scheme>=0&&scheme<=(mode==0?7:5))),"invalid delta operator mode");
    Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});
    auto t=grid::prepare(input,support,direction,grid,width,radius);
    Tensors f;for(const auto& v:fields)f.push_back(v?*v:Tensor{});
    const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    vector(t[MASS],x,x.scalar_type(),nr,"reference masses");
    vector(f[QRHO],x,x.scalar_type(),n,"query densities");vector(f[RRHO],x,x.scalar_type(),nr,"reference densities");
    auto scalar=[&](int k,int64_t count,bool optional=false,bool broadcast=false) {
        if(optional&&!f[k].defined())return;
        tensor(f[k],x,x.scalar_type(),"scalar field");
        STD_TORCH_CHECK(f[k].dim()==1&&(f[k].size(0)==count||(broadcast&&f[k].size(0)==1)),"invalid scalar field shape");
    };
    auto field=[&](int k,int64_t count,int rank,bool optional=false) {
        if(optional&&!f[k].defined())return;
        tensor(f[k],x,x.scalar_type(),"vector/matrix field");
        STD_TORCH_CHECK(f[k].dim()==rank+1&&f[k].size(0)==count,"invalid field shape");
        for(int d=1;d<=rank;++d)STD_TORCH_CHECK(f[k].size(d)==D,"invalid field axes");
    };
    scalar(VOLUME,nr,true);field(L,n,2,true);
    if(f[A].defined()){scalar(A,n);field(B,n,1);field(GA,n,1);field(GB,n,2);}
    if(mode==0) {
        scalar(QFIELD,n,true);scalar(RFIELD,nr,true);
        STD_TORCH_CHECK(f[QFIELD].defined()==f[RFIELD].defined(),"scalar fields must be paired");
        if(scheme==0||scheme==3||scheme==5){field(QGRL,n,1);field(RGRL,nr,1);}
        if(scheme==1||scheme==4){field(QGR,n,1);field(RGR,nr,1);}
        if(scheme==7)field(GRAVITY,n,1);
    } else if(mode==1){field(QVEL,n,1);field(RVEL,nr,1);}
    else {scalar(QP,n,false,true);scalar(RP,nr,false,true);if(flags[6]) {
        STD_TORCH_CHECK(mask.has_value(),"surface mask required");vector(*mask,x,ScalarType::Int,n,"query surface mask");}}
    Parameters p{parameters[0],parameters[1],parameters[2],parameters[3],parameters[4],mode,scheme,bool(flags[2]),bool(flags[3]),bool(flags[4]),bool(flags[6])};
    b={f,mask?*mask:Tensor{},Tensor{},p};return t;
}
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::optional<Tensor>& mask,const std::vector<double>& parameters,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction){
    Buffers b{};auto t=prepare(geometry,fields,mask,parameters,flags,kernel,support,direction,b);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);const int mode=b.parameters.mode;
    auto out=mode==0?stable::new_empty(x,{n}):stable::new_empty(x,{n,D});b.output=out;
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,kernel,support,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);
    return out;
}
void density_gpu(const Tensors&,const DensityBuffers&,int,int,int);
OptionalTensors density(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& parameters,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,const Tensors& grid,double width,int64_t radius,double normalization,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 DensityBuffers b{};auto t=prepare(geometry,fields,std::nullopt,parameters,flags,kernel,support,direction,b.primal,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0);
 STD_TORCH_CHECK((b.primal.parameters.mode==0||b.primal.parameters.mode==1)&&product>=0&&product<=2&&directions.size()==DensitySlots&&mask>=0&&mask<(int64_t(1)<<DensitySlots),"invalid density diffusion product layout/mode");
 b.grid=grid;b.width=width;b.radius=int(radius);b.normalization=normalization;b.mask=mask;b.product=int(product);b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};if(bar){tensor(*bar,x,x.scalar_type(),"diffusion cotangent");const int rank=b.primal.parameters.mode==0?1:2;STD_TORCH_CHECK(bar->dim()==rank&&bar->size(0)==n&&(rank==1||bar->size(1)==x.size(1)),"invalid diffusion cotangent shape");}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<DensitySlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"density diffusion product requires floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"density diffusion direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid density diffusion direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.primal.output=b.primal.parameters.mode==0?stable::new_zeros(x,{n}):stable::new_zeros(x,{n,x.size(1)});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 density_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else{if(b.primal.parameters.mode==0)execute(DensityRows{b},t,support,direction,6,CpuLauncher{},kernel);else execute(VelocityRows{b},t,support,direction,6,CpuLauncher{},kernel);}
 if(product!=1)return {b.primal.output};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("delta_operator(Tensor?[] geometry, Tensor?[] fields, Tensor? surface_mask, float[] parameters, int[] flags, int kernel, int support, int direction) -> Tensor");
    m.impl("delta_operator",TORCH_BOX(&forward));
    m.def("delta_density(Tensor?[] geometry, Tensor?[] fields, float[] parameters, int[] flags, int kernel, int support, int direction, Tensor[] grid, float width, int radius, float normalization, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("delta_density",TORCH_BOX(&density));
    m.def("delta_products(Tensor?[] geometry, Tensor?[] fields, float[] parameters, int[] flags, int kernel, int support, int direction, Tensor[] grid, float width, int radius, float normalization, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("delta_products",TORCH_BOX(&density));
}
}
