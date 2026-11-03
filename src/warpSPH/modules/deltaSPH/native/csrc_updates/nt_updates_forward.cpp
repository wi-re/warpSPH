#include "nt_updates.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::delta_updates {
void gpu(const Tensors&,const Tensor&,const Tensor&,const Tensors&,int);
Tensors forward(const Tensors& f,const std::optional<Tensor>& kinds,const std::optional<Tensor>& keep,int64_t mode) {
    STD_TORCH_CHECK((mode==0&&f.size()==8)||(mode==1&&f.size()==4),"invalid update fields");
    const auto& x=f[0];
    STD_TORCH_CHECK(x.dim()==2&&x.size(1)>=1&&x.size(1)<=3,"invalid update shape");
    STD_TORCH_CHECK((x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double)&&
        (x.device().is_cpu()||x.is_cuda()),"invalid update device/precision");
    const auto n=x.size(0),D=x.size(1);
    for(int k=0;k<int(f.size());++k) {
        tensor(f[k],x,x.scalar_type(),"update field");
        const bool scalar=mode==0?k>=6:k>=2;
        STD_TORCH_CHECK(f[k].dim()==(scalar?1:2)&&f[k].size(0)==n&&(scalar||f[k].size(1)==D),"invalid update field shape");
    }
    if(mode==1){STD_TORCH_CHECK(kinds.has_value(),"kinds required");vector(*kinds,x,ScalarType::Int,n,"kinds");}
    if(keep) {
        tensor(*keep,x,x.scalar_type(),"keep mask");
        STD_TORCH_CHECK(keep->dim()==2&&keep->size(0)==n&&keep->size(1)==1,"keep must have shape [N,1]");
    }
    Tensors out{stable::new_empty(x,{n,D}),stable::new_empty(x,{n,D}),stable::new_empty(x,{n}),
        stable::new_empty(x,{n},mode==0?ScalarType::Bool:x.scalar_type())};
    const Tensor kind=kinds?*kinds:Tensor{},mask=keep?*keep:Tensor{};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(f,kind,mask,out,mode);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch(f,kind,mask,out,mode,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("delta_updates(Tensor[] fields, Tensor? kinds, Tensor? keep, int mode) -> Tensor[]");
    m.impl("delta_updates",TORCH_BOX(&forward));
}
}
