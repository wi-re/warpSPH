#include "nt_primitives.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::meshless_primitives {
void gpu(const Tensors&,const Tensors&,int,int,bool,double,double);
Tensors forward(const Tensors& f,int64_t D,int64_t mode,bool floor_pressure,double nngb,double ball) {
    STD_TORCH_CHECK((mode==0&&f.size()==3)||(mode==1&&f.size()==4),"invalid primitive fields");
    STD_TORCH_CHECK(D>=1&&D<=3,"invalid primitive dimension");const auto& x=f[0];
    STD_TORCH_CHECK((x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double)&&
        (x.device().is_cpu()||x.is_cuda()),"invalid primitive precision/device");
    const auto n=x.size(0);
    for(const auto& field:f)tensor(field,x,x.scalar_type(),"primitive field");
    if(mode==0) {
        STD_TORCH_CHECK(x.dim()==2&&x.size(1)==D+2,"Q must have shape [N,D+2]");
        vector(f[1],x,x.scalar_type(),n,"volume");
    }else for(int k=0;k<3;++k)vector(f[k],x,x.scalar_type(),n,"diagnostic field");
    STD_TORCH_CHECK(f.back().dim()==1&&(f.back().size(0)==n||f.back().size(0)==1),"gamma must be scalar or a particle field");
    Tensors out;
    if(mode==0)out={stable::new_empty(x,{n}),stable::new_empty(x,{n,D}),stable::new_empty(x,{n}),stable::new_empty(x,{n})};
    else out={stable::new_empty(x,{n}),stable::new_empty(x,{n}),stable::new_empty(x,{n})};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(f,out,D,mode,floor_pressure,nngb,ball);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch(f,out,D,mode,floor_pressure,nngb,ball,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("meshless_primitives(Tensor[] fields, int dimension, int mode, bool floor_pressure, float nngb, float ball) -> Tensor[]");
    m.impl("meshless_primitives",TORCH_BOX(&forward));
}
}
