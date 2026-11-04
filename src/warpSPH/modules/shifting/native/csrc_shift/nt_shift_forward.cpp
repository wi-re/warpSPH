#include "nt_shift.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::shift {
void gpu(const Tensors&,const Buffers&,int,int,int,int);
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& values,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FieldCount&&values.size()==4&&flags.size()==4,"invalid shifting layout");
    const auto mode=flags[0];STD_TORCH_CHECK(mode>=0&&mode<=2&&valid_kernel(kernel),"invalid shifting operation/kernel");
    Tensors flat;for(const auto& f:geometry)flat.push_back(f?*f:Tensor{});
    auto t=prepare_pair_geometry(flat,support,direction);const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    Buffers b{};for(const auto& f:fields)b.fields.push_back(f?*f:Tensor{});
    b.R=values[0];b.W0=values[1];b.rho0=values[2];b.normalization=values[3];b.exponent=int(flags[1]);b.rowStart=flags[2];b.volumeWeighted=bool(flags[3]);
    STD_TORCH_CHECK(b.rowStart>=0,"invalid shifting row start");
    for(int field=0;field<FieldCount;++field)if(b.fields[field].defined())tensor(b.fields[field],x,x.scalar_type(),"shifting field");
    if(mode==2) {
        for(int field:{QVelocity,RVelocity})STD_TORCH_CHECK(b.fields[field].defined()&&b.fields[field].sizes().vec()==std::vector<int64_t>({field==QVelocity?n:nr,D}),"invalid shifting velocity shape");
    }else {
        vector(t[MASS],x,x.scalar_type(),nr,"reference masses");vector(b.fields[QRho],x,x.scalar_type(),n,"query density");vector(b.fields[RRho],x,x.scalar_type(),nr,"reference density");
        if(b.fields[Volume].defined())vector(b.fields[Volume],x,x.scalar_type(),nr,"reference volumes");
        if(b.fields[A].defined()) {
            vector(b.fields[A],x,x.scalar_type(),n,"CRK A");
            for(int field:{B,GradA})STD_TORCH_CHECK(b.fields[field].defined()&&b.fields[field].sizes().vec()==std::vector<int64_t>({n,D}),"invalid CRK vector shape");
            STD_TORCH_CHECK(b.fields[GradB].defined()&&b.fields[GradB].sizes().vec()==std::vector<int64_t>({n,D,D}),"invalid CRK gradient B shape");
        }
        if(b.fields[L].defined())STD_TORCH_CHECK(b.fields[L].sizes().vec()==std::vector<int64_t>({n,D,D}),"invalid shifting renormalization shape");
    }
    b.out=mode==2?stable::new_empty(x,{n}):stable::new_empty(x,{n,D});
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,mode,kernel,support,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else dispatch<Serial>(t,b,mode,kernel,support,direction,CpuLauncher{});
    return b.out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("shifting(Tensor?[] geometry, Tensor?[] fields, float[] values, int[] flags, int kernel, int support, int direction) -> Tensor");
    m.impl("shifting",TORCH_BOX(&forward));
}
}
