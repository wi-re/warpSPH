#include "nt_support.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::support {
void gpu(const Tensors&,const Buffers&,int,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t mode,bool weighted,bool tabulated,double step,double normalization,int64_t kernel,int64_t support,int64_t direction,const Tensors& grid,double width,int64_t radius) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==6,"invalid support tensor layout");
    STD_TORCH_CHECK((mode==0||mode==1)&&valid_kernel(kernel),"invalid support operation/kernel");
    STD_TORCH_CHECK(step>0&&std::isfinite(step)&&normalization>0&&std::isfinite(normalization),"invalid support scale");
    Tensors flat;for(const auto& t:geometry)flat.push_back(t?*t:Tensor{});
    auto t=grid::prepare(flat,support,direction,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0);
    Buffers b{};for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});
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
    b.outputs={stable::new_empty(x,{n})};if(mode==1)b.outputs.push_back(stable::new_empty(x,{n}));
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,kernel,support,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);
    return b.outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("support_moments(Tensor?[] geometry, Tensor?[] fields, int mode, bool weighted, bool tabulated, float step, float normalization, int kernel, int support, int direction, Tensor[] grid, float width, int radius) -> Tensor[]");
    m.impl("support_moments",TORCH_BOX(&forward));
}
}
