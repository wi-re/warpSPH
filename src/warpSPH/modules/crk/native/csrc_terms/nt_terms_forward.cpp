#include "nt_terms.h"
#include "execution/cpu.h"
namespace sph_native::frontend::crk_terms {
void gpu(const Tensors&,const Tensors&,const Tensors&,int);
void validate(const Tensors& t) {
    STD_TORCH_CHECK(t.size()==7,"invalid moment tensor layout");const auto& x=t[0];
    STD_TORCH_CHECK(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double,"invalid moment precision");
    STD_TORCH_CHECK(x.device().is_cpu()||x.is_cuda(),"invalid moment device");
    STD_TORCH_CHECK(x.dim()==1&&t[1].dim()==2,"invalid moment shapes");const auto n=x.size(0),D=t[1].size(1);
    STD_TORCH_CHECK(D>=1&&D<=3,"invalid moment dimension");
    const std::vector<std::vector<int64_t>> shapes{{n},{n,D},{n,D,D},{n,D},{n,D,D},{n,D,D,D},{n}};
    for(int k=0;k<7;++k){tensor(t[k],x,k==6?ScalarType::Int:x.scalar_type(),"moment");STD_TORCH_CHECK(t[k].sizes()==shapes[k],"invalid moment shape");}
}
void execute(const Tensors& t,const Tensors& out,const Tensors& seeds,int mode) {
    if(t[0].is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,out,seeds,mode);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch(t,out,seeds,mode,CpuLauncher{});
}
Tensors allocate(const Tensors& t) {
    const auto& x=t[0];const auto n=x.size(0),D=t[1].size(1);
    return {stable::new_empty(x,{n}),stable::new_empty(x,{n,D}),stable::new_empty(x,{n,D}),stable::new_empty(x,{n,D,D})};
}
Tensors forward(const Tensors& t){validate(t);auto out=allocate(t);execute(t,out,{},0);return out;}
Tensors product(const Tensors& t,const Tensors& seeds,bool jvp) {
    validate(t);Tensors out;
    if(jvp){out=allocate(t);STD_TORCH_CHECK(seeds.size()==6,"invalid tangent layout");}
    else{for(int k=0;k<6;++k)out.push_back(stable::new_empty(t[k],t[k].sizes()));STD_TORCH_CHECK(seeds.size()==4,"invalid cotangent layout");}
    const auto targets=jvp?Tensors(t.begin(),t.begin()+6):Tensors{t[0],t[1],t[1],t[2]};
    for(size_t k=0;k<seeds.size();++k)if(seeds[k].defined()){tensor(seeds[k],targets[k],targets[k].scalar_type(),"product seed");STD_TORCH_CHECK(seeds[k].sizes()==targets[k].sizes(),"invalid product seed shape");}
    execute(t,out,seeds,jvp?2:1);return out;
}
Tensor inverse(const Tensor& matrix) {
    STD_TORCH_CHECK(matrix.dim()==3&&matrix.size(1)==matrix.size(2)&&matrix.size(1)>=1&&matrix.size(1)<=3,"invalid inverse shape");
    STD_TORCH_CHECK(matrix.device().is_cpu()||matrix.is_cuda(),"invalid inverse device");
    tensor(matrix,matrix,matrix.scalar_type(),"matrix");
    STD_TORCH_CHECK(matrix.scalar_type()==ScalarType::Float||matrix.scalar_type()==ScalarType::Double,"invalid inverse precision");
    auto out=stable::new_empty(matrix,matrix.sizes());execute({matrix,matrix},{out},{},3);return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("crk_terms(Tensor[] moments) -> Tensor[]");m.impl("crk_terms",TORCH_BOX(&forward));
    m.def("crk_terms_product(Tensor[] moments, Tensor[] seeds, bool jvp) -> Tensor[]");m.impl("crk_terms_product",TORCH_BOX(&product));
    m.def("crk_terms_inverse(Tensor matrix) -> Tensor");m.impl("crk_terms_inverse",TORCH_BOX(&inverse));
}
}
