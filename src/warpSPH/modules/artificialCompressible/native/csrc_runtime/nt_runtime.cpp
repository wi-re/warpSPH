#include "nt_runtime.h"
#include "execution/cpu.h"
#include "torch/validation.h"
#include <cmath>
namespace sph_native::frontend::ac_runtime {
void arithmetic_gpu(const Tensors&,const std::vector<double>&,int,const Tensor&);
void select_gpu(const Tensors&,bool);
Tensor arithmetic(const Tensors& input,const std::vector<double>& c,int64_t mode,const Tensor& out){
    const int inputs[]={2,3,3,2,4},coefficients[]={1,3,2,2,3};
    STD_TORCH_CHECK(mode>=0&&mode<5&&input.size()==inputs[mode]&&c.size()==coefficients[mode],"invalid ACSPH arithmetic layout");
    STD_TORCH_CHECK(out.scalar_type()==ScalarType::Float||out.scalar_type()==ScalarType::Double,"ACSPH arithmetic needs FP32/FP64");
    for(const auto& x:input){tensor(x,out,out.scalar_type(),"ACSPH arithmetic input");STD_TORCH_CHECK(x.numel()==out.numel(),"ACSPH arithmetic extent differs");}
    tensor(out,out,out.scalar_type(),"ACSPH arithmetic output");for(auto v:c)STD_TORCH_CHECK(std::isfinite(v),"nonfinite ACSPH arithmetic coefficient");
    if(out.is_cuda()){
#ifdef WITH_CUDA
        arithmetic_gpu(input,c,int(mode),out);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else if(out.scalar_type()==ScalarType::Float)arithmetic_typed<float>(input,c,int(mode),out,CpuLauncher{});
    else arithmetic_typed<double>(input,c,int(mode),out,CpuLauncher{});
    return out;
}
void select(const Tensors& t,bool cells){
    STD_TORCH_CHECK(t.size()==9,"invalid ACSPH selection layout");const auto& x=t[0];const auto n=x.size(0);
    STD_TORCH_CHECK(x.dim()==2&&x.size(1)==2&&(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double),"ACSPH selection needs 2D FP32/FP64 coordinates");
    tensor(x,x,x.scalar_type(),"ACSPH selection coordinates");vector(t[1],x,x.scalar_type(),n,"ACSPH supports");
    vector(t[2],x,ScalarType::Int,n,"ACSPH kinds");tensor(t[3],x,x.scalar_type(),"ACSPH cells");STD_TORCH_CHECK(t[3].sizes()==x.sizes(),"ACSPH cells extent differs");
    STD_TORCH_CHECK((t[4].scalar_type()==ScalarType::Int||t[4].scalar_type()==ScalarType::Long)&&(t[6].scalar_type()==ScalarType::Int||t[6].scalar_type()==ScalarType::Long),"ACSPH indices need int32/int64");
    vector(t[4],x,t[4].scalar_type(),n,"ACSPH offsets");vector(t[5],x,ScalarType::Int,n,"ACSPH counts");
    vector(t[6],x,t[6].scalar_type(),t[6].numel(),"ACSPH neighbors");vector(t[7],x,ScalarType::Int,n,"ACSPH selected counts");
    vector(t[8],x,t[6].scalar_type(),t[6].numel(),"ACSPH selected neighbors");
    if(x.is_cuda()){
#ifdef WITH_CUDA
        select_gpu(t,cells);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else if(x.scalar_type()==ScalarType::Float)CpuLauncher{}(n,selection<float>(t,cells));
    else CpuLauncher{}(n,selection<double>(t,cells));
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){
    m.def("ac_arithmetic(Tensor[] input, float[] coefficients, int mode, Tensor(a!) out) -> Tensor(a!)");m.impl("ac_arithmetic",TORCH_BOX(&arithmetic));
    m.def("ac_select_rows(Tensor(a!)[] buffers, bool source_cells) -> ()");m.impl("ac_select_rows",TORCH_BOX(&select));
}
}
