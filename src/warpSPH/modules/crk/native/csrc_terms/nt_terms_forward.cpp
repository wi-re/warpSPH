#include "nt_terms.h"
#include "execution/cpu.h"
namespace sph_native::frontend::crk_terms {
void gpu(const Tensors&,const Tensors&);
Tensors forward(const Tensors& t) {
    STD_TORCH_CHECK(t.size()==7,"invalid moment tensor layout");
    const auto& x=t[0];
    STD_TORCH_CHECK(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double,"invalid moment precision");
    STD_TORCH_CHECK(x.device().is_cpu()||x.is_cuda(),"invalid moment device");
    STD_TORCH_CHECK(x.dim()==1&&t[1].dim()==2,"invalid moment shapes");
    const auto n=x.size(0),D=t[1].size(1);
    STD_TORCH_CHECK(D>=1&&D<=3,"invalid moment dimension");
    const std::vector<std::vector<int64_t>> shapes{{n},{n,D},{n,D,D},{n,D},{n,D,D},{n,D,D,D},{n}};
    for(int k=0;k<7;++k) {
        tensor(t[k],x,k==6?ScalarType::Int:x.scalar_type(),"moment");
        STD_TORCH_CHECK(t[k].dim()==int64_t(shapes[k].size()),"invalid moment rank");
        for(int d=0;d<t[k].dim();++d)STD_TORCH_CHECK(t[k].size(d)==shapes[k][d],"invalid moment axis");
    }
    Tensors out{stable::new_empty(x,{n}),stable::new_empty(x,{n,D}),stable::new_empty(x,{n,D}),stable::new_empty(x,{n,D,D})};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,out);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else dispatch(t,out,CpuLauncher{});
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("crk_terms(Tensor[] moments) -> Tensor[]");m.impl("crk_terms",TORCH_BOX(&forward));
}
}
